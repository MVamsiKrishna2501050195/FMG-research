"""Print done/total per priority block and an ETA from measured unit times.

python scripts/progress.py [--speedup 4]   (speedup: divide sandbox ETA for a faster machine)
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fmg import grid  # noqa: E402


def report(speedup: float = 1.0) -> str:
    recs = grid.timings()
    fails = {r["uid"] for r in recs if r.get("status") != "ok"}
    lines = ["| block | experiment | done | failed/oom | total | measured unit time (median s) | ETA remaining (h, this machine) |",
             "|---|---|---|---|---|---|---|"]
    tot_left = 0.0
    for pr, label, exp, *_ in grid.BLOCKS:
        us = grid.units([pr])
        done = sum(u.done for u in us)
        nf = sum(u.uid in fails and not u.done for u in us)
        left = sum(grid.estimate_seconds(u, recs) for u in us if not u.done)
        tot_left += left
        meas = sorted(r["seconds"] for r in recs if r.get("status") == "ok" and r["exp"] == exp)
        med = f"{meas[len(meas)//2]:.0f}" if meas else "-"
        lines.append(f"| {pr} | {label} | {done} | {nf} | {len(us)} | {med} | {left/3600:.1f} |")
    lines.append(f"\nTotal ETA remaining on this machine: {tot_left/3600:.1f} h"
                 + (f"; with speed-up x{speedup:g}: {tot_left/3600/speedup:.1f} h" if speedup != 1 else ""))
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--speedup", type=float, default=1.0)
    print(report(ap.parse_args().speedup))
