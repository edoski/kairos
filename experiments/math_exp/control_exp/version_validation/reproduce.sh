#!/bin/sh
# Run from the repository root with its archived inputs and original virtual environment.
set -eu
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
export POLARS_MAX_THREADS=2 MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/kairos-version-mpl"
pkg=experiments.math_exp.control_exp.version_validation
py=.venv/bin/python
if [ "${1:-}" = --verify ]; then
    exec "$py" -m "$pkg.manifest" --verify
fi
"$py" -m "$pkg.reference"
"$py" -m pytest -q tests/test_version_validation*.py
"$py" -m "$pkg.histories" --pilot
"$py" -m "$pkg.histories"
"$py" -m "$pkg.support" --pilot
"$py" -m "$pkg.replay" --stage pilot
"$py" -m "$pkg.support"
"$py" -m "$pkg.replay" --stage test
"$py" -m "$pkg.calibration"
"$py" -m "$pkg.manifest"
"$py" -m "$pkg.manifest" --verify
