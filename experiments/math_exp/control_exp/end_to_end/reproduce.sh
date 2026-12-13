#!/bin/sh
# Run from the repository root in a separate checkout with the archived local inputs.
# Outputs use the project's existing outputs/control_exp convention.
set -eu
test -f docs/math_dev/math_correction.md
export PYTHONPATH=.:src MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.venv/bin/python
pkg=experiments.math_exp.control_exp.end_to_end
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kairos-e2e-mpl"
mkdir -p "$MPLCONFIGDIR"
stage() {
  module=$1
  shift
  "$py" -m "$pkg.$module" "$@"
}
"$py" -m pytest -q tests/test_end_to_end*.py
stage cohort
stage rolling quotes
stage cohort --attach-priority
stage rolling actions
stage rolling cap-audit
stage rolling verify
stage timing_reference
stage execution
stage execution_history
stage bellman pilot
stage bellman convergence
stage bellman validation
stage laurent_historical
stage laurent 2026-07-19 --pilot
stage laurent 2026-07-19
# Generate the additional conditional-log actions to evaluate the sensitivity with
# the same validation families as in the final report. This never selects a model.
stage bellman conditional
stage study validation --pilot
stage study validation
stage study validation --sigma 3
stage study validation --sigma 5
# Restore and verify the pre-replay LBF specification before generating test actions.
"$py" - <<'PY'
from pathlib import Path
src=Path("experiments/math_exp/control_exp/end_to_end/laurent_freeze.json")
dst=Path("outputs/control_exp/end_to_end/laurent/freeze.json")
if dst.exists() and dst.read_bytes()!=src.read_bytes():
    raise ValueError("Frozen Laurent specification mismatch")
if not dst.exists():
    dst.write_bytes(src.read_bytes())
PY
stage verify freeze
stage bellman test
stage bellman combine
stage bellman fine_actions
for day in 2026-07-20 2026-07-21; do stage laurent "$day"; done
stage laurent_audit --sensitivity
stage laurent_audit
stage study test
stage study test --sigma 3
stage study test --sigma 5
stage study test --age-reset
stage study test --shared-rank
stage fresh_identity
stage fresh_identity --score
stage diagnostics
# A normal Jupyter installation can execute the notebook directly. The command
# below also works without a kernel socket and refreshes the same charts/tables.
"$py" - <<'PY'
from pathlib import Path
from experiments.math_exp.control_exp.end_to_end import metrics
p = Path("outputs/control_exp/end_to_end")
src = p/"replay/test/exact.parquet"
out = p/"analysis"
metrics.write_analysis(src,out,extra_references=("bellman_ar","laurent_80","laurent_90","laurent_95","laurent_99"))
metrics.audit_scenarios(p/"replay",out)
metrics.combined_frontier(p/"replay",out)
metrics.audit_crn(src,src.with_name("crn.parquet"),out)
PY
stage verify verify
stage verify check
