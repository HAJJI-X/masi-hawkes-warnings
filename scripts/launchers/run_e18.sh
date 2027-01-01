#!/usr/bin/env bash
# E18 on a 16 vCPU machine: rebuild the international index CSVs, add ARLOGIT and GARCH_rc to every run
# directory (one process per directory, 16 at a time), then the analysis.
set -eu
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RES=results
mkdir -p $RES/logs
if [ ! -d data/raw/intl_zenodo_18190364/indices ]; then
  (cd data/raw/intl_zenodo_18190364 && [ -d unpacked/daily_data ] || unzip -q -o data.zip -d unpacked)
  $PY scripts/prep_intl_indices.py
fi
ls -d $RES/e1_e3_masi $RES/e8_*/ $RES/w2_*/ $RES/e14_*/ $RES/e13_*/ | sed 's#/$##' \
  | xargs -P 16 -I{} sh -c "$PY scripts/e18_extra_baselines.py {} > $RES/logs/e18_\$(basename {}).log 2>&1 || echo FAIL {}"
$PY scripts/e18_analyze.py > $RES/logs/e18_analyze.log 2>&1
echo e18 done
