#!/usr/bin/env bash
# E13 (14 international indices) and E14 (volatility relative extreme loss days on the six Moroccan series).
# Rolling refits, both cuts, five seeds. Seven jobs side by side on one GPU.
set -u
cd "$(dirname "$0")/../.."
OUT=results
MA=data/raw/longer_masi/zenodo_21879963
IN=data/raw/intl_zenodo_18190364/indices
COMMON="--modes rolling --seeds 10"
{
  echo "$MA/masi_log_returns_candidate.csv $OUT/e14_MASI --event vol"
  for T in ATW BCP BOA CIH ATL; do echo "$MA/stocks/$T.csv $OUT/e14_$T --event vol"; done
  for T in BVSP MERV MXX KS11 TWII HSI SZSE GSPC FTSE GDAXI FCHI IBEX N225 AORD; do echo "$IN/$T.csv $OUT/e13_$T"; done
} > $OUT/ext10_jobs.txt
run_one() {
  set -- $1
  name=$(basename $2)
  .venv/bin/python scripts/run_hybrid_robust.py --returns $1 --out $2 $COMMON ${3:-} ${4:-} > $OUT/$name.log 2>&1
  echo "$(date) $name exit $?"
}
export -f run_one
export OUT COMMON
xargs -P 7 -I{} bash -c 'run_one "$@"' _ {} < $OUT/ext10_jobs.txt
echo "$(date) SEEDS10 done"
