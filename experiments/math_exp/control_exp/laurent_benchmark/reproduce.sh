#!/bin/sh
# Run from the repository root. Read only the released July inputs, models and vintages.
set -eu
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export UV_NO_SYNC=1 UV_OFFLINE=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-${TMPDIR:-/tmp}/kairos-lbf-uv}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/kairos-lbf-mpl}"
export RUFF_CACHE_DIR="${RUFF_CACHE_DIR:-${TMPDIR:-/tmp}/kairos-lbf-ruff}"
py=.venv/bin/python
pkg=experiments.math_exp.control_exp.laurent_benchmark
out=outputs/control_exp/laurent_benchmark
code=experiments/math_exp/control_exp/laurent_benchmark
case "${1:-}" in
    ""|--preflight) ;;
    *) echo "Usage: sh $0 [--preflight]" >&2; exit 2 ;;
esac
test -x "$py" || { echo "Missing project Python: $py" >&2; exit 1; }
for tool in uv c++ git; do
    command -v "$tool" >/dev/null || { echo "Missing local tool: $tool" >&2; exit 1; }
done
mkdir -p "$MPLCONFIGDIR"
# Verify required interfaces up front. Importing the benchmark does not need scikit-learn.
"$py" - <<'PY'
from pathlib import Path
from importlib import import_module

for package in ("numpy", "pandas", "scipy", "torch", "pyarrow", "nbformat", "IPython",
                "matplotlib", "pytest", "vulture", "ruff", "blockweaver"):
    import_module(package)

from experiments.math_exp.control_exp.end_to_end import cohort, execution
from experiments.math_exp.control_exp.end_to_end.bellman import verified_sequential

data = Path("outputs/control_exp")
required = [Path("docs/math_dev/math_correction.md"),
            Path("docs/math_dev/protocollo_benchmark_laurent.md"),
            Path("outputs/zenodo-22094893/datasets") / execution.CORPUS / "blocks.parquet",
            data / "e2e_validation/manifest.json",
            data / "paper_timing/kairos_ethereum_actions.parquet"]
for day in cohort.DAYS:
    raw = data / ("mempool_pilot" if day == "2026-07-19" else "phase7_6/days") / day
    required.extend([raw / f"{day}.csv.zip", raw / "full_audit.json",
                     data / "e2e_validation/histories" / f"landmarks_{day}.parquet"])
missing = [str(p) for p in required if not p.is_file()]
if missing:
    raise SystemExit("Missing frozen inputs:\n" + "\n".join(missing))
verified_sequential()
print(f"{len(required)} input files and the 64-prototype checkpoint available")
PY
"$py" -m experiments.math_exp.control_exp.e2e_validation.receipt verify
test "${1:-}" != --preflight || exit 0

mkdir -p "$out/calibrated" "$out/qa"
stage() { module=$1; shift; "$py" -m "$pkg.$module" "$@"; }
# Keep full diagnostics even when a check fails; propagate its exit code.
log_check() {
    label=$1; shift
    if "$@" > "$out/qa/$label.log" 2>&1; then
        cat "$out/qa/$label.log"
    else
        rc=$?
        cat "$out/qa/$label.log" >&2
        exit "$rc"
    fi
}
log_check pytest "$py" -m pytest -q tests/test_lbf*.py tests/test_end_to_end*.py tests/test_e2e_validation*.py
log_check ruff .venv/bin/ruff check "$code"/*.py tests/test_lbf*.py
log_check vulture uv run vulture
stage historical_fixed_order > "$out/historical_fixed_order.json"
stage inputs
stage inputs --verify-market
stage forecast_replay
stage forecast_convergence
stage calibrated train > "$out/calibrated/training.log"
stage calibrated fit
stage calibrated validation
stage evaluate pilot --calibrated
stage evaluate_verify pilot
stage evaluate_policies pilot
stage metrics pilot
# Rebuild the originally frozen raw validation before producing the combined panel.
stage evaluate validation
stage metrics freeze-raw
cp "$out/evaluation/validation.parquet" "$out/evaluation/validation_raw.tmp"
mv "$out/evaluation/validation_raw.tmp" "$out/evaluation/validation_raw.parquet"
stage evaluate validation --calibrated
stage evaluate_verify validation
stage evaluate_policies validation
stage metrics freeze
stage metrics validation
stage evaluate_bounds validation --calibrated
# Both matching rules are frozen before either test replay.
stage calibrated test
stage evaluate test
stage metrics test-raw
stage evaluate test --calibrated
stage evaluate_verify test
stage evaluate_policies test
stage metrics test
stage evaluate_bounds test --calibrated
stage metrics_resources
stage inputs_calibration --forecasts "$out/forecast"
stage inputs_calibrated_support validation
stage inputs_calibrated_support test
stage verify
stage report_tables --check
stage execute_notebook
stage reproduce_compare
stage manifest record
stage manifest verify
