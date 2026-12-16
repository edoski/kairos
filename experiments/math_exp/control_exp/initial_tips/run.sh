#!/bin/sh
set -eu
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 POLARS_MAX_THREADS=3 MPLBACKEND=Agg
root=experiments/math_exp/control_exp/initial_tips
.venv/bin/python -m pytest -q "$root" tests/test_mempool_replay.py tests/test_joint_replay.py tests/test_joint_analysis.py
exec .venv/bin/python -u -m experiments.math_exp.control_exp.initial_tips.run "$@"
