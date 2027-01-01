#!/usr/bin/env bash
# Scores and tests for the extension (E13 to E17) after the ten seed runs. No training.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
RES=results
for d in $RES/e13_*/ $RES/e14_*/; do
  $PY scripts/analyze_hybrid_robust.py "$d" > /dev/null && echo "ok $d" || echo "FAIL $d"
done
for w in e14 e13em e13dev e13; do $PY scripts/pooled_test.py --window $w > /dev/null && echo "ok pooled $w"; done
for w in main w2 e14 e13; do
  for s in combo_test combo_checks combo_partner_test e15_gw_test e16_week_ahead; do
    $PY scripts/$s.py --window $w > /dev/null && echo "ok $s $w" || echo "FAIL $s $w"
  done
done
$PY scripts/summarize_e13_e14.py > /dev/null && echo "ok summary"
$PY scripts/kernel_ext_summary.py > /dev/null && echo "ok kernels"
