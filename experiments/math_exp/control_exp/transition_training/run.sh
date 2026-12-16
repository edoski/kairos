#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/kairos-transition-mpl"
unset PYTHONOPTIMIZE
pkg=experiments.math_exp.control_exp.transition_training
if [[ "${1:-}" == "--verify" ]]; then
    exec .venv/bin/python -m "$pkg.verify" "${2:?directory required}"
fi
out=${1:-"outputs/control_exp/transition_training/$(date -u +%Y%m%dT%H%M%SZ)"}
.venv/bin/python -m pytest -q tests/test_transition_{training,metrics,inclusion}.py
.venv/bin/python -u -m "$pkg.study" "$out"
.venv/bin/python -m "$pkg.verify" "$out"
printf 'Risultati in %s\n' "$out"
