#!/bin/bash
# ACSIncome-3S type-aware HGB at rate 0.05 with the train cap 20000 (uncapped units are OOM-killed on this
# 976 MB machine). Waits for run_all.sh, then writes to audit_cap20000/ (kept separate from audit/). Resumable.
cd "$(dirname "$0")"
while pgrep -f run_all.sh >/dev/null; do sleep 30; done
for s in 0 1 2 3 4 5 6 7 8 9; do
  [ -f "audit_cap20000/ACSIncome-3S/typeaware__HGB__seed$s.csv" ] && continue
  ${PYTHON:-python} run_unit005.py --dataset ACSIncome-3S --arm typeaware --model HGB --seed $s --train-cap 20000 \
    || echo "[$(date +%T)] FAILED capped ACSIncome-3S typeaware HGB $s rc=$?"
done
echo "[$(date +%T)] CAPPED DONE: $(ls audit_cap20000/ACSIncome-3S/*.csv 2>/dev/null | wc -l)/10"
