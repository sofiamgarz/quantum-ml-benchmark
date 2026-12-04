import numpy as np
import pytest
from sklearn.model_selection import cross_val_score

from qmlbench import statevector as sv
from qmlbench.data import ad_hoc, ad_hoc_values, breast_cancer, haar_unitary
from qmlbench.kernels import (
    fidelity_kernel,
    off_diagonal_variance,
    projected_kernel,
    with_shot_noise,
    zz_states,
)
from qmlbench.models import QuantumKernelSVC, VariationalClassifier
from qmlbench.stats import corrected_resampled_ttest, naive_paired_ttest

RNG = np.random.default_rng(1)


def test_breast_cancer_matches_the_uci_description():
    d = breast_cancer()
    assert d.x.shape == (569, 30)
    assert d.y.sum() == 212  # malignant = 1
    assert (d.y == 0).sum() == 357


def test_ad_hoc_labels_respect_the_gap_and_are_balanced():
    d = ad_hoc(50, qubits=2, gap=0.3, seed=3)
    assert np.bincount(d.y).tolist() == [50, 50]
    assert ((d.x > 0) & (d.x <= 2 * np.pi)).all()
    v = haar_unitary(4, np.random.default_rng(3))
    f = ad_hoc_values(d.x, v)
    assert (f[d.y == 1] > 0.3).all()
    assert (f[d.y == 0] < -0.3).all()


def test_haar_unitary_is_unitary():
    u = haar_unitary(8, RNG)
    assert np.allclose(u.conj().T @ u, np.eye(8))


def test_kernels_are_valid():
    x = RNG.uniform(0, np.pi, (20, 4))
    s = zz_states(x)
    k = fidelity_kernel(s, s)
    assert np.allclose(np.diag(k), 1)
    assert np.allclose(k, k.T)
    assert np.linalg.eigvalsh(k).min() > -1e-10  # positive semi-definite
    b = sv.bloch_vectors(s, 4)
    kp = projected_kernel(b, b, gamma=0.7)
    assert np.allclose(np.diag(kp), 1)
    assert np.linalg.eigvalsh(kp).min() > -1e-10


def test_projected_kernel_formula():
    # one qubit: ||rho - rho'||_F^2 = |r - r'|^2 / 2 for Bloch vectors r, r'
    r1, r2 = np.array([[[0.0, 0.0, 1.0]]]), np.array([[[1.0, 0.0, 0.0]]])
    rho = [
        0.5 * (np.eye(2) + r[0, 0, 0] * np.array([[0, 1], [1, 0]]) + r[0, 0, 2] * np.diag([1, -1]))
        for r in (r1, r2)
    ]
    frob = np.sum(np.abs(rho[0] - rho[1]) ** 2)
    assert projected_kernel(r1, r2, gamma=1.0)[0, 0] == pytest.approx(np.exp(-frob))


def test_bandwidth_one_concentrates_the_kernel():
    x = RNG.standard_normal((60, 10))
    wide = fidelity_kernel(zz_states(x, bandwidth=1.0), zz_states(x, bandwidth=1.0))
    narrow = fidelity_kernel(zz_states(x, bandwidth=0.05), zz_states(x, bandwidth=0.05))
    assert off_diagonal_variance(wide) < 1e-3 < off_diagonal_variance(narrow)


def test_shot_noise_is_unbiased_and_keeps_a_unit_diagonal():
    k = np.full((30, 30), 0.3)
    np.fill_diagonal(k, 1)
    noisy = with_shot_noise(k, 1000, np.random.default_rng(0), symmetric=True)
    assert np.allclose(np.diag(noisy), 1)
    assert np.allclose(noisy, noisy.T)
    assert noisy[~np.eye(30, dtype=bool)].mean() == pytest.approx(0.3, abs=0.01)


def test_quantum_kernel_learns_its_own_ad_hoc_data():
    d = ad_hoc(40, qubits=2, seed=0)
    model = QuantumKernelSVC(bandwidth=1.0, C=10, entanglement="full")
    assert cross_val_score(model, d.x, d.y, cv=4).mean() > 0.95


def test_variational_classifier_learns_a_simple_rule():
    x = RNG.uniform(0, np.pi, (80, 2))
    y = (x[:, 0] > np.pi / 2).astype(int)
    model = VariationalClassifier(layers=1, epochs=60, lr=0.1).fit(x, y)
    assert (model.predict(x) == y).mean() > 0.9
    assert np.allclose(model.predict_proba(x).sum(1), 1)


def test_corrected_ttest_is_more_conservative():
    a = np.array([0.95, 0.96, 0.94, 0.97, 0.95, 0.96, 0.95, 0.94, 0.96, 0.95])
    b = a - 0.01 + RNG.normal(0, 0.01, len(a))
    diff, _, p = corrected_resampled_ttest(a, b, test_fraction=0.2)
    assert diff == pytest.approx(np.mean(a - b))
    assert p > naive_paired_ttest(a, b)


def test_corrected_ttest_known_value():
    d = np.array([0.02, 0.01, 0.03, 0.0, 0.02])
    _, t, p = corrected_resampled_ttest(d, np.zeros(5), test_fraction=0.2)
    expected_t = d.mean() / np.sqrt((1 / 5 + 0.25) * d.var(ddof=1))
    assert t == pytest.approx(expected_t)
    assert 0 < p < 1
