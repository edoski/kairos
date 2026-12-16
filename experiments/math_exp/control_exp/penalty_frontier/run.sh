#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
here=experiments/math_exp/control_exp/penalty_frontier
pkg=experiments.math_exp.control_exp.penalty_frontier
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=2 MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/kairos-mpl-m1412"
unset PYTHONOPTIMIZE
if [[ "${1:-}" == "--verify" ]]; then
    .venv/bin/python -m "$pkg.verify" "${2:-$here/results}" --verify
    exit
fi
dest=${1:-"$here/replay_$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir "$dest"
.venv/bin/python -u -m "$pkg.compute" "$dest"
.venv/bin/python -m "$pkg.analyze" "$dest"
.venv/bin/python -m "$pkg.plot" "$dest"
.venv/bin/python -m "$pkg.verify" "$dest"
printf 'Risultati in %s\n' "$dest"
