"""Resumable, memory-guarded driver for the full grid.

python scripts/run_full.py --budget-minutes 45 [--priorities P1 P2] [--retry-failed]
                           [--rss-limit-mb 520] [--as-limit-mb 1000]

* One unit at a time, each in its own subprocess (memory fully released between units).
* Every child gets three guards so that only the child can die: RLIMIT_AS (hard address-space
  ceiling), oom_score_adj = 1000 (the kernel OOM killer picks the child first) and an RSS
  watchdog in this driver that kills the child above --rss-limit-mb.
* A child that is killed for memory is logged as `oom`. It is retried ONCE with its training
  set capped at --oom-train-cap rows (stratified label x group; the cap is written into the unit
  CSV); if that also fails it is logged and skipped (never retried in a loop).
* Finished units (CSV exists) are skipped; a unit is only started if its measured duration fits
  in the remaining budget; a unit still running at the deadline is killed and re-run next time.
"""
from __future__ import annotations

import argparse, json, os, resource, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fmg import grid  # noqa: E402


def _rss_mb(pid: int) -> float:
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def run_guarded(argv, timeout_s, rss_limit_mb, as_limit_mb):
    """Run a child under memory guards. Returns (status, returncode, stdout, stderr, peak_rss)."""
    def pre():
        lim = int(as_limit_mb * 1024 * 1024)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        try:
            with open("/proc/self/oom_score_adj", "w") as f:
                f.write("1000")
        except OSError:
            pass
    env = dict(os.environ, MALLOC_ARENA_MAX="2", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               MKL_NUM_THREADS="2", PYTHONWARNINGS="ignore")
    tag = f"{os.getpid()}_{abs(hash(tuple(argv)))}"
    out_f = open(grid.FULL / f"_child_{tag}.out", "w+"); err_f = open(grid.FULL / f"_child_{tag}.err", "w+")
    p = subprocess.Popen(argv, cwd=ROOT, stdout=out_f, stderr=err_f, preexec_fn=pre, env=env)
    t0, peak, status = time.time(), 0.0, None
    while p.poll() is None:
        r = _rss_mb(p.pid); peak = max(peak, r)
        if r > rss_limit_mb:
            p.kill(); status = "oom"; break
        if time.time() - t0 > timeout_s:
            p.kill(); status = "timeout"; break
        time.sleep(0.2)
    p.wait()
    out_f.seek(0); err_f.seek(0); out, err = out_f.read(), err_f.read(); out_f.close(); err_f.close()
    for f in (out_f.name, err_f.name):
        Path(f).unlink(missing_ok=True)
    if status is None:
        if p.returncode == 0:
            status = "ok"
        elif p.returncode in (-signal.SIGKILL, 137) or "MemoryError" in err or "cannot allocate" in err \
                or "std::bad_alloc" in err:
            status = "oom"
        else:
            status = "fail"
    return status, p.returncode, out, err, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-minutes", type=float, default=45)
    ap.add_argument("--priorities", nargs="*", default=None)
    ap.add_argument("--only-seed", type=int, default=None, help="restrict to one seed (timing checks)")
    ap.add_argument("--only-model", default=None)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--safety", type=float, default=1.25, help="multiplier on estimated unit time")
    ap.add_argument("--rss-limit-mb", type=float, default=520)
    ap.add_argument("--as-limit-mb", type=float, default=1000)
    ap.add_argument("--oom-train-cap", type=int, default=20_000)
    ap.add_argument("--workers", type=int, default=1,
                    help="units run concurrently (1 on a 1 GB sandbox; e.g. 4 on an 8-core/16 GB laptop)")
    a = ap.parse_args()
    t_end = time.time() + 60 * a.budget_minutes
    faildir = grid.FULL / "_failures"; faildir.mkdir(parents=True, exist_ok=True)
    (grid.FULL / "_timings").mkdir(parents=True, exist_ok=True)
    # --priorities order is honoured (e.g. P2 P4 P3); default = grid.BLOCKS order
    sel = [u for pr in a.priorities for u in grid.units([pr])] if a.priorities else grid.units()
    pending = [u for u in sel if not u.done
               and (a.only_seed is None or u.seed == a.only_seed) and (a.only_model is None or u.model == a.only_model)]
    if not a.retry_failed:
        pending = [u for u in pending if not (faildir / f"{u.uid}.txt").exists()]
    print(f"{len(pending)} pending units", flush=True)
    stop = {"flag": False}

    def one(u):
        if u.done or stop["flag"]:
            return
        left = t_end - time.time()
        est = grid.estimate_seconds(u, grid.timings()) * a.safety
        if est > left:
            print(f"STOP: next unit {u.uid} needs ~{est:.0f}s, {left:.0f}s left in budget", flush=True)
            stop["flag"] = True
            return
        cmd = [sys.executable, str(ROOT / "scripts/run_unit.py"), *u.argv()]
        status, rc, out, err, peak = run_guarded(cmd, left, a.rss_limit_mb, a.as_limit_mb)
        cap = None
        if status == "oom":
            print(f"OOM {u.uid} (peak rss {peak:.0f} MB) -> retry once with train cap {a.oom_train_cap}", flush=True)
            cap = a.oom_train_cap
            status, rc, out, err, peak = run_guarded(cmd + ["--train-cap", str(cap)], t_end - time.time(),
                                                     a.rss_limit_mb, a.as_limit_mb)
        if status == "timeout":
            print(f"STOP: {u.uid} hit the budget deadline and was killed (will re-run next call)", flush=True)
            stop["flag"] = True
            return
        if status != "ok" or not u.done:
            (faildir / f"{u.uid}.txt").write_text(
                f"status={status} returncode={rc} peak_rss_mb={peak:.0f} train_cap={cap}\n{out[-2000:]}\n{err[-4000:]}")
            rec = {"uid": u.uid, "exp": u.exp, "dataset": u.dataset, "arm": u.arm, "model": u.model,
                   "seed": u.seed, "status": status, "returncode": rc, "peak_rss_mb": round(peak), "train_cap": cap}
            (grid.FULL / "_timings" / f"{u.uid}.json").write_text(json.dumps(rec))
            print(f"{status.upper()} {u.uid} rc={rc} peak={peak:.0f}MB cap={cap} (logged, skipped)", flush=True)
        else:
            last = out.strip().splitlines()[-1] if out.strip() else u.uid
            print(f"{last} peak={peak:.0f}MB{' CAP=' + str(cap) if cap else ''} [{(t_end - time.time())/60:.1f} min left]",
                  flush=True)

    if a.workers <= 1:
        for u in pending:
            one(u)
            if stop["flag"]:
                return
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, pending))
    print("ALL SELECTED UNITS DONE" if all(u.done for u in grid.units(a.priorities)) else "pass finished", flush=True)


if __name__ == "__main__":
    main()
