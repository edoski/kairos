"""Boosting logistico monotono di profondità due per la fase 7.6.6."""

import io
import json
import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from scipy.special import expit


def _fit(x, y, model, target_idx):
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    estimator = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_iter=100,
        max_depth=2,
        min_samples_leaf=50,
        monotonic_cst=[1, *([0] * (x.shape[1] - 1))],
        interaction_cst="no_interactions" if model == "boost_add" else None,
        early_stopping=False,
        random_state=42,
    )
    with threadpool_limits(limits=1):
        estimator.fit(x, y)
        reference = estimator.predict_proba(x[:256])[:, 1]

    cuts = set()

    def tree(nodes, i):
        node = nodes[i]
        if node["is_leaf"]:
            return float(node["value"])
        feature, threshold = int(node["feature_idx"]), float(node["num_threshold"])
        if feature == target_idx:
            cuts.add(threshold)
        return [feature, threshold, tree(nodes, node["left"]), tree(nodes, node["right"])]

    # L'esportazione usa i nodi numerici di sklearn. Ogni fit verifica le probabilità native.
    trees = [tree(iteration[0].nodes, 0) for iteration in estimator._predictors]
    return {
        "intercept": float(estimator._baseline_prediction.item()),
        "trees": trees,
        "target_cuts": sorted(cuts),
        "reference": reference.tolist(),
        "version": sklearn.__version__,
    }


def _external_python():
    override = os.environ.get("KAIROS_SKLEARN_PYTHON")
    if override:
        return override
    conda = shutil.which("conda")
    if conda:
        envs = Path(conda).resolve().parents[1] / "envs"
        # L'ambiente di ricerca locale ha sklearn in un ambiente Conda separato.
        matches = sorted(envs.glob("*/lib/python*/site-packages/scikit_learn-1.7.1.dist-info"))
        if matches:
            return str(matches[0].parents[3] / "bin/python")
    raise RuntimeError(
        "Serve scikit-learn (versione verificata 1.7.1) oppure KAIROS_SKLEARN_PYTHON "
        "con il percorso di un interprete locale che lo contiene."
    )


def fit_boost(train, model, columns):
    """Ritorna probabilità native e soglie in target_x per integrare gli scenari a gruppi."""
    if model not in ("boost_add", "boost_pair") or columns[0] != "log_q":
        raise ValueError("Specificare boost_add o boost_pair con log_q come primo ingresso")
    x = train[list(columns)].to_numpy(dtype=float)
    y = train.y.to_numpy()
    if not np.isfinite(x).all() or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Il boosting richiede ingressi finiti ed entrambe le classi")
    target_idx = columns.index("target_x") if "target_x" in columns else -1
    if find_spec("sklearn") is not None:
        result = _fit(x, y, model, target_idx)
        backend = "notebook"
    else:
        data = io.BytesIO()
        np.savez(data, x=x, y=y)
        run = subprocess.run(
            [_external_python(), __file__, model, str(target_idx)],
            input=data.getvalue(),
            capture_output=True,
        )
        if run.returncode:
            raise RuntimeError(f"Stima sklearn fallita: {run.stderr.decode(errors='replace')}")
        result = json.loads(run.stdout)
        backend = "external_python"

    def predict(values):
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(columns) or not np.isfinite(values).all():
            raise ValueError("Matrice di previsione non conforme alle colonne di training")

        def leaf(node):
            if isinstance(node, float):
                return node
            feature, threshold, left, right = node
            return np.where(values[:, feature] <= threshold, leaf(left), leaf(right))

        score = np.full(len(values), result["intercept"])
        for root in result["trees"]:
            score += leaf(root)
        return expit(score)

    np.testing.assert_allclose(predict(x[:256]), result["reference"], rtol=0, atol=1e-12)
    predict.target_cuts = np.array(result["target_cuts"], dtype=float)
    predict.sklearn_version = result["version"]
    predict.fit_backend = backend
    return predict


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as data:
        fitted = _fit(data["x"], data["y"], sys.argv[1], int(sys.argv[2]))
    print(json.dumps(fitted, allow_nan=False))
