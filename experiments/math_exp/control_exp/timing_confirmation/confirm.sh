#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH="$root:$root/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kairos_mpl" XDG_CACHE_HOME="${TMPDIR:-/tmp}/kairos_cache"
exec "$root/.venv/bin/python" -P -m experiments.math_exp.control_exp.timing_confirmation.prospective.confirm "$@"
