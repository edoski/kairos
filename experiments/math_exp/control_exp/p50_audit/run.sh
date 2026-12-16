#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
pkg=experiments.math_exp.control_exp.p50_audit
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=2 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/kairos-p50-mpl
unset PYTHONOPTIMIZE
py=.venv/bin/python
if [[ "${1:-}" = --verify ]]; then
    dest="${2:-outputs/p50_audit}"
    "$py" -m "$pkg.receipt" "$dest" --verify
    "$py" -m "$pkg.check" "$dest"
    exit
fi
[[ "$(git branch --show-current)" = math-dev-modular-bellman ]]
dest="${1:-outputs/p50_audit_$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir "$dest"
printf 'Output: %s\n' "$dest"
"$py" -m pytest -q -p no:cacheprovider tests/test_full_control_{analysis,features,replay,solver}.py
for stage in replica support sweep analyze account export check figures report receipt; do
    "$py" -u -m "$pkg.$stage" "$dest"
done
