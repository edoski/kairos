#!/bin/bash
# Dalla radice del repository, con il Corpus e i fit archiviati già disponibili localmente.
set -euo pipefail
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kairos_mpl" XDG_CACHE_HOME="${TMPDIR:-/tmp}/kairos_cache"
py=.venv/bin/python
pkg=experiments.math_exp.control_exp.epoch_history
out=outputs/control_exp/epoch_history
"$py" -m "$pkg.data" full 30d 90d
"$py" -m "$pkg.audit" validation
"$py" -m "$pkg.evaluate" validation --archived-signals "$out/full/mlp/s2026/e018.pt" "$out/full/activity/s2026/e018.pt"
milestones=()
for window in full 30d 90d; do
    seeds=(2026)
    points=(e018 u010404)
    if [[ $window == full ]]; then
        seeds+=(2027)
        points=(e018 e030 e050 e100 e200)
    fi
    for arch in mlp activity; do
        for seed in "${seeds[@]}"; do
            "$py" -m "$pkg.train" "$window" "$arch" "$seed"
            for point in "${points[@]}"; do
                milestones+=("$out/$window/$arch/s$seed/$point.pt")
            done
        done
    done
done
"$py" -m "$pkg.evaluate" validation "${milestones[@]}"
"$py" -m "$pkg.verify_training"
"$py" -m "$pkg.verify" validation "${milestones[@]}"
"$py" -m "$pkg.results" lock
"$py" -m "$pkg.audit" testing
"$py" -m "$pkg.evaluate" testing "${milestones[@]}"
"$py" -m "$pkg.verify" testing "${milestones[@]}"
"$py" -m "$pkg.results" summarize
"$py" -m "$pkg.plots"
"$py" -m "$pkg.report_tables"
"$py" -m "$pkg.report_tables" --check
"$py" -m "$pkg.results" manifest
