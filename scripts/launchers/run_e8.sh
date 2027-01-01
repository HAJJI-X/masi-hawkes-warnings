#!/usr/bin/env bash
# E8: the five stocks under the frozen protocol, rolling refits only.
# One process per stock, run side by side on one GPU (the models are small).
set -u
cd "$(dirname "$0")/../.."
DEP=data/raw/longer_masi/zenodo_21879963
OUT=results
for T in ATW BCP BOA CIH ATL; do
  nohup .venv/bin/python scripts/run_hybrid_robust.py --returns $DEP/stocks/$T.csv \
    --out $OUT/e8_$T --modes rolling > $OUT/e8_$T.log 2>&1 < /dev/null &
done
echo "launched"
