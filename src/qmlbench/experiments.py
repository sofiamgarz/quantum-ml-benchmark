"""The experiments behind every figure and table in the README.

Each function writes CSV files under results/. All randomness is seeded.

Protocol for the main benchmark (the same for every model):
- outer loop: stratified 5-fold cross-validation repeated 3 times (15 test folds);
- inner loop: 3-fold grid search on the outer training fold only, scored by accuracy
  (the headline metric; tuning on ROC AUC instead sometimes picked models that rank
  patients well but call almost everyone benign, so the tuning target matters);
- all preprocessing (scaling, PCA) is fitted inside the pipeline, on training data only;
- the variational classifier has a fixed configuration (2 layers, 60 epochs, learning
  rate 0.1) chosen before the benchmark, because tuning it in the inner loop would
  cost 30x more simulation time. This favours no one: it is the only untuned model.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from . import statevector as sv
from .data import Dataset, ad_hoc, breast_cancer
from .kernels import fidelity_kernel, off_diagonal_variance, projected_kernel, zz_states
from .models import QuantumKernelSVC, VariationalClassifier
from .stats import corrected_resampled_ttest, naive_paired_ttest
from .vqc import Architecture, expectation, train

QUBITS = 6  # PCA components = qubits for the breast cancer benchmark
OUTER = {"n_splits": 5, "n_repeats": 3, "random_state": 0}
INNER = StratifiedKFold(3, shuffle=True, random_state=1)
INNER_SCORING = "accuracy"

FIDELITY_GRID = {"bandwidth": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], "C": [0.1, 1, 10, 100]}
PROJECTED_GRID = {
    "bandwidth": [0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
    "gamma": [0.1, 1, 10],
    "C": [1, 10, 100],
}


# --- I/O --------------------------------------------------------------------------------------


def write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _number(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


# --- the model zoo ----------------------------------------------------------------------------


def _grid(step: str, grid: dict) -> dict:
    return {f"{step}__{k}": v for k, v in grid.items()}


def _tuned(steps: list, grid: dict) -> GridSearchCV:
    pipe = Pipeline(steps)
    name = steps[-1][0]
    return GridSearchCV(pipe, _grid(name, grid), cv=INNER, scoring=INNER_SCORING, n_jobs=4)


def classical_models(reduce: int | None) -> dict:
    """Four standard classifiers, optionally on the same PCA features the quantum models get."""

    def pre():
        steps = [("scale", StandardScaler())]
        if reduce:
            steps += [("pca", PCA(reduce)), ("rescale", StandardScaler())]
        return steps

    tag = f" ({reduce} PCA)" if reduce else ""
    return {
        f"logistic regression{tag}": _tuned(
            pre() + [("m", LogisticRegression(max_iter=5000))],
            {"C": [0.001, 0.01, 0.1, 1, 10, 100]},
        ),
        f"RBF SVM{tag}": _tuned(
            pre() + [("m", SVC())], {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1, 10]}
        ),
        f"random forest{tag}": _tuned(
            pre() + [("m", RandomForestClassifier(300, random_state=0))],
            {"max_depth": [None, 5], "min_samples_leaf": [1, 3]},
        ),
        f"MLP{tag}": _tuned(
            pre() + [("m", MLPClassifier(max_iter=3000, random_state=0))],
            {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2]},
        ),
    }


def quantum_models(pre: list, entanglement: str, vqc_pre: list) -> dict:
    def q(**kw):
        return QuantumKernelSVC(entanglement=entanglement, **kw)

    return {
        "quantum kernel": _tuned(pre() + [("m", q())], FIDELITY_GRID),
        "quantum kernel, no entanglement": _tuned(
            pre() + [("m", QuantumKernelSVC(entanglement="none"))], FIDELITY_GRID
        ),
        "projected quantum kernel": _tuned(pre() + [("m", q(kind="projected"))], PROJECTED_GRID),
        "variational classifier": Pipeline(vqc_pre() + [("m", VariationalClassifier())]),
    }


def zoo(dataset: Dataset) -> dict[str, tuple[str, object]]:
    """{model name: (family, estimator)} for a dataset."""
    if dataset.name == "breast_cancer":

        def pre():
            return [
                ("scale", StandardScaler()),
                ("pca", PCA(QUBITS)),
                ("rescale", StandardScaler()),
            ]

        def vqc_pre():
            return [
                ("scale", StandardScaler()),
                ("pca", PCA(QUBITS)),
                ("angle", MinMaxScaler((0, np.pi))),
            ]

        classical = {**classical_models(QUBITS), **classical_models(None)}
        quantum = quantum_models(pre, "linear", vqc_pre)
    else:  # ad hoc data is already angles in [0, 2 pi]

        def pre():
            return [("identity", FunctionTransformer())]

        classical = classical_models(None)
        quantum = quantum_models(pre, "full", pre)
    return {
        **{k: ("classical", v) for k, v in classical.items()},
        **{k: ("quantum", v) for k, v in quantum.items()},
    }


# --- 1. the benchmark ---------------------------------------------------------------------------


def _scores(model, x, y) -> dict:
    pred = model.predict(x)
    score = model.decision_function(x) if hasattr(model, "decision_function") else None
    if score is None:
        score = model.predict_proba(x)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "roc_auc": roc_auc_score(y, score),
        "sensitivity": recall_score(y, pred, pos_label=1),
        "specificity": recall_score(y, pred, pos_label=0),
    }


def benchmark(dataset: Dataset, out: Path) -> Path:
    rows = []
    folds = list(RepeatedStratifiedKFold(**OUTER).split(dataset.x, dataset.y))
    for name, (family, model) in zoo(dataset).items():
        for i, (tr, te) in enumerate(folds):
            t = time.perf_counter()
            fitted = model.fit(dataset.x[tr], dataset.y[tr])
            seconds = time.perf_counter() - t
            params = fitted.best_params_ if hasattr(fitted, "best_params_") else {}
            params = {k.split("__", 1)[1]: v for k, v in params.items()}
            rows.append(
                {
                    "dataset": dataset.name,
                    "model": name,
                    "family": family,
                    "fold": i,
                    **_scores(fitted, dataset.x[te], dataset.y[te]),
                    "fit_seconds": round(seconds, 3),
                    "best_params": json.dumps(params, default=str),
                }
            )
        r = [x for x in rows if x["model"] == name]
        print(
            f"{dataset.name:15s} {name:38s} acc {np.mean([x['accuracy'] for x in r]):.3f}",
            flush=True,
        )
    return write_csv(rows, out)


def summarise(rows: list[dict], metric: str = "accuracy") -> list[dict]:
    """Mean and spread per model, and a corrected t-test against the best classical model."""
    test_fraction = 1 / OUTER["n_splits"]
    out = []
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        sub = [r for r in rows if r["dataset"] == ds]
        models = list(dict.fromkeys(r["model"] for r in sub))
        score = {m: np.array([r[metric] for r in sub if r["model"] == m]) for m in models}
        family = {r["model"]: r["family"] for r in sub}
        best = max((m for m in models if family[m] == "classical"), key=lambda m: score[m].mean())
        for m in models:
            diff, t, p = corrected_resampled_ttest(score[m], score[best], test_fraction)
            out.append(
                {
                    "dataset": ds,
                    "model": m,
                    "family": family[m],
                    "metric": metric,
                    "mean": float(score[m].mean()),
                    "sd": float(score[m].std(ddof=1)),
                    "best_classical": best,
                    "difference": diff,
                    "p_corrected": p if m != best else 1.0,
                    "p_naive": naive_paired_ttest(score[m], score[best]) if m != best else 1.0,
                }
            )
    return out


# --- 2. kernel concentration vs qubits ---------------------------------------------------------


def _pca_angles(x: np.ndarray, n: int) -> np.ndarray:
    z = PCA(n).fit_transform(StandardScaler().fit_transform(x))
    return StandardScaler().fit_transform(z)


def concentration(out_kernel: Path, out_accuracy: Path) -> tuple[Path, Path]:
    """How the kernel values and the accuracy change as qubits (PCA components) grow.

    Kernel statistics use the whole dataset (they describe the kernel, not a
    model); accuracies use 5-fold CV with the bandwidth/C tuned inside each fold.
    """
    d = breast_cancer()
    kernel_rows, acc_rows = [], []
    outer = StratifiedKFold(5, shuffle=True, random_state=0)
    for n in range(2, 15, 2):
        x = _pca_angles(d.x, n)
        for b in (1.0, 0.1):
            states = zz_states(x, 2, b, "linear")
            kf = fidelity_kernel(states, states)
            kp = projected_kernel(sv.bloch_vectors(states, n), sv.bloch_vectors(states, n), 1.0)
            for kind, k in (("fidelity", kf), ("projected", kp)):
                mask = ~np.eye(len(k), dtype=bool)
                kernel_rows.append(
                    {
                        "qubits": n,
                        "bandwidth": b,
                        "kernel": kind,
                        "mean_offdiag": float(k[mask].mean()),
                        "var_offdiag": off_diagonal_variance(k),
                    }
                )
        pre = [("scale", StandardScaler()), ("pca", PCA(n)), ("rescale", StandardScaler())]
        small = {"bandwidth": [0.02, 0.05, 0.1, 0.2, 0.5, 1.0], "C": [1, 10, 100]}
        models = {
            "quantum kernel, bandwidth 1": _tuned(
                pre + [("m", QuantumKernelSVC())], {"C": [1, 10, 100]}
            ),
            "quantum kernel, bandwidth tuned": _tuned(pre + [("m", QuantumKernelSVC())], small),
            "projected kernel, tuned": _tuned(
                pre + [("m", QuantumKernelSVC(kind="projected"))], {**small, "gamma": [0.1, 1, 10]}
            ),
            "RBF SVM": _tuned(
                pre + [("m", SVC())], {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1]}
            ),
        }
        for name, model in models.items():
            acc = cross_val_score(model, d.x, d.y, cv=outer, scoring="accuracy")
            acc_rows.append(
                {
                    "qubits": n,
                    "model": name,
                    "accuracy": float(acc.mean()),
                    "sd": float(acc.std(ddof=1)),
                }
            )
            print(f"concentration n={n:2d} {name:34s} {acc.mean():.3f}", flush=True)
    return write_csv(kernel_rows, out_kernel), write_csv(acc_rows, out_accuracy)


def kernel_matrices(out: Path, qubits: int = 12, samples: int = 80) -> Path:
    """Kernel matrices on a label-sorted subset, at bandwidth 1 and 0.05 (for the heatmap)."""
    d = breast_cancer()
    x = _pca_angles(d.x, qubits)
    rng = np.random.default_rng(0)
    idx = np.concatenate(
        [rng.choice(np.flatnonzero(d.y == c), samples // 2, replace=False) for c in (0, 1)]
    )
    rows = []
    for b in (1.0, 0.05):
        s = zz_states(x[idx], 2, b, "linear")
        k = fidelity_kernel(s, s)
        for i in range(len(idx)):
            for j in range(len(idx)):
                rows.append({"bandwidth": b, "i": i, "j": j, "k": float(k[i, j])})
    return write_csv(rows, out)


# --- 3. shot noise -----------------------------------------------------------------------------

SHOTS = [10, 30, 100, 300, 1000, 3000, 10000, None]


def shot_noise(out: Path) -> Path:
    """Accuracy when every kernel entry is estimated from a finite number of circuit runs."""
    d = breast_cancer()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    rows = []
    for qubits, bandwidth in ((6, 0.05), (12, 0.02)):  # the bandwidths tuning picks
        pre = [("scale", StandardScaler()), ("pca", PCA(qubits)), ("rescale", StandardScaler())]
        x = _pca_angles(d.x, qubits)
        s = zz_states(x, 2, bandwidth, "linear")
        k = fidelity_kernel(s, s)
        mean_k = float(k[~np.eye(len(k), dtype=bool)].mean())
        for shots in SHOTS:
            model = Pipeline(
                pre + [("m", QuantumKernelSVC(bandwidth=bandwidth, C=10, shots=shots))]
            )
            acc = cross_val_score(model, d.x, d.y, cv=cv, scoring="accuracy")
            n_train = int(len(d.y) * 0.8)
            n_test = len(d.y) - n_train
            circuits = n_train * (n_train - 1) // 2 + n_test * n_train
            rows.append(
                {
                    "qubits": qubits,
                    "bandwidth": bandwidth,
                    "mean_offdiag_kernel": mean_k,
                    "shots": shots if shots else "exact",
                    "accuracy": float(acc.mean()),
                    "sd": float(acc.std(ddof=1)),
                    "circuit_runs": circuits * shots if shots else "",
                }
            )
            print(f"shots n={qubits} b={bandwidth} {shots}: {acc.mean():.3f}", flush=True)
    return write_csv(rows, out)


# --- 4. barren plateaus ------------------------------------------------------------------------


def barren_plateaus(out: Path, samples: int = 400) -> Path:
    """Variance of one gradient component over random parameters, as the circuit grows."""
    rng = np.random.default_rng(4)
    rows = []
    for n in range(2, 13):
        for depth_rule in ("2 layers", "n layers"):
            layers = 2 if depth_rule == "2 layers" else n
            arch = Architecture(n, layers)
            thetas = rng.uniform(0, 2 * np.pi, (samples, arch.n_params))
            x = rng.uniform(0, np.pi, (samples, n))
            for observable in ("local", "global"):
                shift = np.zeros(arch.n_params)
                shift[0] = np.pi / 2  # the first RY on qubit 0
                plus = expectation(arch, thetas + shift, x, observable)
                minus = expectation(arch, thetas - shift, x, observable)
                grad = 0.5 * (plus - minus)
                rows.append(
                    {
                        "qubits": n,
                        "depth": depth_rule,
                        "observable": observable,
                        "grad_variance": float(grad.var()),
                    }
                )
        print(f"barren plateaus n={n}", flush=True)
    return write_csv(rows, out)


# --- 5. training curves and the ad hoc decision regions -------------------------------------


def training_curves(out: Path) -> Path:
    d = breast_cancer()
    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=0).split(d.x, d.y))
    pre = Pipeline(
        [("scale", StandardScaler()), ("pca", PCA(QUBITS)), ("angle", MinMaxScaler((0, np.pi)))]
    )
    xtr = pre.fit_transform(d.x[tr])
    xte = np.clip(pre.transform(d.x[te]), 0, np.pi)
    rows = []
    for layers in (1, 2, 4):
        arch = Architecture(QUBITS, layers)
        res = train(arch, xtr, d.y[tr], epochs=100, lr=0.1, seed=0)
        test_acc = float(
            np.mean((expectation(arch, res.theta, xte) * res.scale + res.offset > 0) == d.y[te])
        )
        for epoch, loss in enumerate(res.losses):
            rows.append({"layers": layers, "epoch": epoch, "loss": loss, "test_accuracy": test_acc})
        print(f"training curve layers={layers} test acc {test_acc:.3f}", flush=True)
    return write_csv(rows, out)


def ad_hoc_regions(out_points: Path, out_grid: Path, resolution: int = 120) -> tuple[Path, Path]:
    """The 2-qubit ad hoc data, the true label function, and two trained models' decisions."""
    from .data import ad_hoc_values, haar_unitary

    d = ad_hoc(200, 2)
    v = haar_unitary(4, np.random.default_rng(0))  # the same V ad_hoc(seed=0) drew first
    quantum = QuantumKernelSVC(bandwidth=1.0, C=10, entanglement="full").fit(d.x, d.y)
    rbf = _tuned(
        [("scale", StandardScaler()), ("m", SVC())],
        {"C": [1, 10, 100, 1000], "gamma": ["scale", 0.1, 1, 10]},
    ).fit(d.x, d.y)
    g = np.linspace(0, 2 * np.pi, resolution)
    gx, gy = np.meshgrid(g, g)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    f = ad_hoc_values(pts, v)
    q = quantum.decision_function(pts)
    r = rbf.decision_function(pts)
    grid = [
        {"x1": a, "x2": b, "truth": t, "quantum": qq, "rbf": rr}
        for (a, b), t, qq, rr in zip(pts, f, q, r, strict=True)
    ]
    points = [{"x1": a, "x2": b, "label": int(c)} for (a, b), c in zip(d.x, d.y, strict=True)]
    return write_csv(points, out_points), write_csv(grid, out_grid)


def run_all(results: Path) -> None:
    # quick experiments first, then the long cross-validated ones
    barren_plateaus(results / "barren_plateaus.csv")
    kernel_matrices(results / "kernel_matrices.csv")
    ad_hoc_regions(results / "ad_hoc_points.csv", results / "ad_hoc_grid.csv")
    training_curves(results / "training_curves.csv")
    shot_noise(results / "shot_noise.csv")
    rows = []
    for ds in (breast_cancer(), ad_hoc(200, 2), ad_hoc(200, 3)):
        benchmark(ds, results / f"benchmark_{ds.name}.csv")
        rows += read_csv(results / f"benchmark_{ds.name}.csv")
    write_csv(summarise(rows, "accuracy") + summarise(rows, "roc_auc"), results / "summary.csv")
    concentration(results / "concentration_kernel.csv", results / "concentration_accuracy.csv")
