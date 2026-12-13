"""PRE-REGISTERED policy v2 (2026-12-07; see FROZEN_POLICY.md). v1 (final_policy.py) is unchanged and reused.

Identical to v1 except the reported estimate when the MNAR detector fires and no shift guard fires:
  - G1 or G2 fires          -> v1 number (max(plain replay, ATC)), flagged (same as v1);
  - else detector fires     -> DoC (adapted to g0 recall, units.LabelFreeBaselines), not replay-MNAR;
  - else                    -> plain replay (same as v1).
Alarm iff dR >= 0.05. Motivated by P2b/P2c/P2e/P2f (COMPAS, Taiwan, German, Adult), so its only held-out
test is ACSIncome-3S (P2g).
"""
from __future__ import annotations

from .final_policy import ALERT, final_policy

CONFIG = {"base": "final_policy v1 (unchanged)", "mnar_branch": "DoC when detector fires and G1, G2 do not",
          "alert_dR": ALERT}


def from_v1(o: dict) -> dict:
    """Map a v1 output dict (final_policy) to the v2 decision."""
    if o["flagged"]:
        dR = o["dR"]
    elif o["detector"]:
        dR = o["DoC"]
    else:
        dR = o["replay"]
    return {**o, "dR": dR, "alarm": bool(dR >= ALERT), "v1_dR": o["dR"]}


def final_policy_v2(*args, **kw) -> dict:
    return from_v1(final_policy(*args, **kw))
