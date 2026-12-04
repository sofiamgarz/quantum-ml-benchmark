"""The two datasets.

1. Breast Cancer Wisconsin (Diagnostic): 569 tumours, 30 features computed
   from images of fine-needle aspirates, labelled malignant or benign. A real,
   public, classical dataset; it ships with scikit-learn, so nothing is
   downloaded. Label 1 = malignant here (the clinically relevant class).

2. The "ad hoc" dataset of Havlicek et al. (2019): points x in [0, 2 pi]^n
   labelled by a measurement on the quantum state the ZZ feature map produces.
   A Haar-random unitary V is applied to |Phi(x)> and the parity Z x ... x Z is
   measured; the label is the sign of its expectation value, and points with
   |<Phi(x)| V^dagger Z..Z V |Phi(x)>| < gap are discarded so the classes are
   separated by a margin. By construction the quantum kernel with the same
   feature map can separate this data perfectly: it is the best case for the
   quantum model, which is exactly why it is included next to a real dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import zz_states


@dataclass(frozen=True)
class Dataset:
    name: str
    x: np.ndarray
    y: np.ndarray
    description: str


def breast_cancer() -> Dataset:
    from sklearn.datasets import load_breast_cancer

    d = load_breast_cancer()
    y = (d.target == 0).astype(int)  # scikit-learn codes malignant as 0; flip it
    return Dataset("breast_cancer", d.data, y, "Breast Cancer Wisconsin (Diagnostic)")


def haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-random unitary from the QR decomposition of a complex Gaussian matrix."""
    z = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def ad_hoc_values(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """<Phi(x)| V^dagger (Z x ... x Z) V |Phi(x)> for each row of x."""
    n = x.shape[1]
    psi = zz_states(x, reps=2, entanglement="full") @ v.T
    parity = np.ones(2**n)
    for q in range(n):
        parity = parity * (1 - 2 * ((np.arange(2**n) >> q) & 1))
    return (np.abs(psi) ** 2) @ parity


def ad_hoc(per_class: int = 200, qubits: int = 2, gap: float = 0.3, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    v = haar_unitary(2**qubits, rng)
    xs, ys = [], []
    counts = [0, 0]
    while min(counts) < per_class:
        x = rng.uniform(0, 2 * np.pi, (4 * per_class, qubits))
        f = ad_hoc_values(x, v)
        for xi, fi in zip(x, f, strict=True):
            label = 1 if fi > gap else 0 if fi < -gap else None
            if label is not None and counts[label] < per_class:
                xs.append(xi)
                ys.append(label)
                counts[label] += 1
    order = rng.permutation(len(ys))
    return Dataset(
        f"ad_hoc_{qubits}q",
        np.array(xs)[order],
        np.array(ys)[order],
        f"ad hoc dataset, {qubits} qubits, gap {gap}",
    )
