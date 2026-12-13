#!/bin/bash
# Resumable driver: all P1/P4 units at rate 0.05, cheapest first, ACSIncome HGB last.
# Re-run the same command to resume; finished units are skipped. Failed units are logged and retried on rerun.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
for ds in German COMPAS Taiwan Adult ACSIncome-3S; do
  for m in LR XGB LGB HGB MLP RF; do
    [ "$ds" = ACSIncome-3S ] && [ "$m" = HGB ] && continue
    for arm in typeaware legacy; do for s in 0 1 2 3 4 5 6 7 8 9; do
      [ -f "audit/$ds/${arm}__${m}__seed$s.csv" ] && continue
      $PY run_unit005.py --dataset $ds --arm $arm --model $m --seed $s || echo "[$(date +%T)] FAILED $ds $arm $m $s rc=$?"
    done; done
  done
done
for arm in legacy typeaware; do for s in 0 1 2 3 4 5 6 7 8 9; do
  [ -f "audit/ACSIncome-3S/${arm}__HGB__seed$s.csv" ] && continue
  $PY run_unit005.py --dataset ACSIncome-3S --arm $arm --model HGB --seed $s || echo "[$(date +%T)] FAILED ACSIncome-3S $arm HGB $s rc=$?"
done; done
echo "[$(date +%T)] ALL DONE: $(ls audit/*/*.csv | wc -l)/600 units"
