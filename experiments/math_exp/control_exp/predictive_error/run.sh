#!/bin/sh
# From the repository root, with the original local Zenodo, model and prefix archives.
set -eu
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kairos_mpl"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/kairos_cache"
py=.venv/bin/python
module=experiments.math_exp.control_exp.predictive_error
out=outputs/control_exp/predictive_error
if [ ! -f "$out/rolling_testing.npy" ] || [ ! -f "$out/rolling_validation.npy" ]; then
    "$py" -m "$module.audit"
fi
for fold in fold1 fold2 development validation testing; do
    if [ ! -f "$out/$fold/inputs.json" ]; then
        "$py" -m "$module.train" "$fold"
    fi
    if [ ! -f "$out/$fold/check.json" ]; then
        "$py" -m "$module.evaluate" "$fold"
    fi
done
"$py" -m "$module.reduce"
"$py" -m "$module.plots"
