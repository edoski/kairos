#!/bin/bash
# Dalla radice del progetto. Ogni ripresa verifica le impronte del run precedente.
set -euo pipefail
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=/tmp/kairos_lr_mpl XDG_CACHE_HOME=/tmp/kairos_lr_cache
py=.venv/bin/python
pkg=experiments.math_exp.control_exp.lr_schedule
"$py" -m "$pkg.donors"
"$py" -m "$pkg.prepare"
"$py" -m "$pkg.train" 2026 &
first=$!
"$py" -m "$pkg.train" 2027 &
second=$!
wait "$first"
wait "$second"
"$py" -m "$pkg.verify_training"
"$py" -m "$pkg.evaluate" selection
"$py" -m "$pkg.evaluate" replay
"$py" -m "$pkg.results"
"$py" -m "$pkg.plots"
"$py" -m "$pkg.verify"
