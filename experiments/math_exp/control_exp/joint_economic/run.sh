#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/kairos-joint-mpl
unset PYTHONOPTIMIZE
pkg=experiments.math_exp.control_exp.joint_economic
py=.venv/bin/python
case "${1:-}" in
    --verify) exec "$py" -m "$pkg.verify" --verify ;;
    "") ;;
    *) echo "Usage: bash $0 [--verify]" >&2; exit 2 ;;
esac
out=outputs/control_exp/joint_economic
if [[ -f "$out/manifest.json" ]]; then
    "$py" -m "$pkg.verify" --verify
fi
"$py" -m "$pkg.reference"
"$py" -m "$pkg.data"
"$py" -m pytest -q tests/test_joint_{policy,data,replay,analysis,reference}.py \
    tests/test_full_control_*.py tests/test_end_to_end_{bellman,execution}.py \
    tests/test_version_validation_replay.py
for stage in parity train evaluate diagnostics transfer curve verify; do
    "$py" -u -m "$pkg.$stage"
done
