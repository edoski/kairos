#!/bin/sh
set -eu
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export POLARS_MAX_THREADS=2 MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/kairos-execution-mpl"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/kairos-execution-cache"
py=.venv/bin/python
"$py" -m pytest -q tests/test_execution_*.py tests/test_version_validation_*.py tests/test_full_control_replay.py tests/test_full_control_solver.py tests/test_full_control_analysis.py
exec "$py" -m experiments.math_exp.control_exp.execution_audit "$@"
