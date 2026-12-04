"""Every model as a scikit-learn estimator, so all of them go through the same
cross-validation, tuning and scoring code. No model gets special treatment.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC

from . import statevector as sv
from .kernels import fidelity_kernel, projected_kernel, with_shot_noise, zz_states
from .vqc import Architecture, decision_function, train

_FEATURE_CACHE: OrderedDict = OrderedDict()
_CACHE_SIZE = 8


def _cached_features(key, compute):
    """Grid search refits the same data with different C and gamma; the quantum
    states only depend on the data and the feature map, so compute them once."""
    if key in _FEATURE_CACHE:
        _FEATURE_CACHE.move_to_end(key)
        return _FEATURE_CACHE[key]
    value = compute()
    _FEATURE_CACHE[key] = value
    if len(_FEATURE_CACHE) > _CACHE_SIZE:
        _FEATURE_CACHE.popitem(last=False)
    return value


class QuantumKernelSVC(ClassifierMixin, BaseEstimator):
    """Support vector machine on a quantum kernel.

    kind="fidelity":  k = |<phi(x)|phi(x')>|^2
    kind="projected": k = exp(-gamma * sum_q ||rho_q(x) - rho_q(x')||^2)
    bandwidth scales the inputs before the feature map (x -> bandwidth * x).
    shots=None uses the exact kernel; an integer simulates estimating every
    entry from that many circuit runs (fidelity kernel only).
    """

    def __init__(
        self,
        kind: str = "fidelity",
        bandwidth: float = 1.0,
        C: float = 1.0,  # noqa: N803 (scikit-learn's name)
        gamma: float = 1.0,
        reps: int = 2,
        entanglement: str = "linear",
        shots: int | None = None,
        random_state: int = 0,
    ):
        self.kind = kind
        self.bandwidth = bandwidth
        self.C = C
        self.gamma = gamma
        self.reps = reps
        self.entanglement = entanglement
        self.shots = shots
        self.random_state = random_state

    def _features(self, x: np.ndarray):
        x = np.ascontiguousarray(x, dtype=float)
        key = (self.kind, self.bandwidth, self.reps, self.entanglement, x.shape, hash(x.tobytes()))

        def compute():
            states = zz_states(x, self.reps, self.bandwidth, self.entanglement)
            if self.kind == "projected":
                return sv.bloch_vectors(states, x.shape[1])
            return states

        return _cached_features(key, compute)

    def _kernel(self, a, b, symmetric: bool) -> np.ndarray:
        if self.kind == "projected":
            return projected_kernel(a, b, self.gamma)
        k = fidelity_kernel(a, b)
        return with_shot_noise(k, self.shots, self._rng, symmetric)

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        self._rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        self.features_ = self._features(x)
        self.train_kernel_ = self._kernel(self.features_, self.features_, symmetric=True)
        self.svc_ = SVC(kernel="precomputed", C=self.C).fit(self.train_kernel_, y)
        return self

    def decision_function(self, x):
        k = self._kernel(self._features(np.asarray(x, dtype=float)), self.features_, False)
        return self.svc_.decision_function(k)

    def predict(self, x):
        return self.classes_[(self.decision_function(x) > 0).astype(int)]


class VariationalClassifier(ClassifierMixin, BaseEstimator):
    """The data re-uploading circuit of `vqc.py`, trained by parameter shift + Adam."""

    def __init__(self, layers: int = 2, epochs: int = 60, lr: float = 0.1, seed: int = 0):
        self.layers = layers
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        self.classes_ = np.unique(y)
        self.arch_ = Architecture(x.shape[1], self.layers)
        self.result_ = train(self.arch_, x, np.asarray(y), self.epochs, self.lr, self.seed)
        return self

    def decision_function(self, x):
        return decision_function(self.arch_, self.result_, np.asarray(x, dtype=float))

    def predict_proba(self, x):
        p = 1 / (1 + np.exp(-self.decision_function(x)))
        return np.column_stack([1 - p, p])

    def predict(self, x):
        return self.classes_[(self.decision_function(x) > 0).astype(int)]
