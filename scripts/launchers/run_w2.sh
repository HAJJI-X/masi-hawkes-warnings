#!/usr/bin/env bash
# E11: second test window (2 Jan 2020 to 9 Jun 2022) for MASI and the five stocks.
# Runs the six series side by side on one GPU.
set -u
cd "$(dirname "$0")/../.."
DEP=data/raw/longer_masi/zenodo_21879963
OUT=results
W="--test-start-date 2020-01-02 --end-date 2022-06-10 --modes rolling"
.venv/bin/python scripts/run_hybrid_robust.py --returns $DEP/masi_log_returns_candidate.csv --out $OUT/w2_MASI $W > $OUT/w2_MASI.log 2>&1 &
for T in ATW BCP BOA CIH ATL; do
  .venv/bin/python scripts/run_hybrid_robust.py --returns $DEP/stocks/$T.csv --out $OUT/w2_$T $W > $OUT/w2_$T.log 2>&1 &
done
wait
echo "$(date) W2 done"
