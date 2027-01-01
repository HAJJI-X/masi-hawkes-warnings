#!/usr/bin/env bash
# E9 ablations of the GRU plus loss kernel arm (NH_L) on MASI, rolling refits, five seeds, GPU.
set -u
cd "$(dirname "$0")/../.."
OUT=results
run() { .venv/bin/python scripts/run_hybrid_robust.py --out $OUT/e9_$1 --arms NH_L --seeds 5 --modes rolling "${@:2}"; }
run seq10 --seq-len 10 &
run seq60 --seq-len 60 &
run hid16 --hidden 16 &
run hid64 --hidden 64 &
run hid128 --hidden 128 &
run fixedH --fixed-half-life &
wait
echo "e9 finished"
