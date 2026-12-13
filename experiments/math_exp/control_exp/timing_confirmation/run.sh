#!/bin/sh
set -eu
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kairos_mpl" XDG_CACHE_HOME="${TMPDIR:-/tmp}/kairos_cache"
exec .venv/bin/python -m experiments.math_exp.control_exp.timing_confirmation.replay
