"""A variational quantum classifier, trained with the parameter-shift rule.

Circuit (data re-uploading, L layers on n qubits):

    for each layer:
        RY(x_q)                 on every qubit      <- the data, loaded again each layer
        RY(theta), RZ(theta)    on every qubit      <- trainable
        CZ between neighbours   (a ring for n > 2)  <- entanglement

The model output is f(x) = s * <Z_0> + c, with a classical scale s and offset c,
and P(y = 1 | x) = sigmoid(f). Training minimises the cross-entropy with Adam.

Gradients. On hardware you cannot backpropagate through a quantum state, but
for gates of the form exp(-i theta P / 2) with P a Pauli, the exact derivative
of any expectation value is

    d<Z>/d theta = ( <Z>(theta + pi/2) - <Z>(theta - pi/2) ) / 2

(Mitarai et al., 2018; Schuld et al., 2019): two more runs of the same circuit
per parameter. That is what is implemented, so the training loop is the one a
quantum device would run; the tests check it against finite differences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import statevector as sv


@dataclass(frozen=True)
class Architecture:
    qubits: int
    layers: int

    @property
    def n_params(self) -> int:
        return 2 * self.qubits * self.layers

    def ring(self) -> list[tuple[int, int]]:
        n = self.qubits
        if n == 1:
            return []
        if n == 2:
            return [(0, 1)]
        return [(q, (q + 1) % n) for q in range(n)]


def expectation(
    arch: Architecture, theta: np.ndarray, x: np.ndarray, observable: str = "local"
) -> np.ndarray:
    """<Z_0> (or <Z...Z> for observable="global") for every row of x (shape (B, qubits)).

    theta is either one parameter vector (P,) shared by the batch, or one per
    sample (B, P), which lets many shifted circuits run as a single batch.
    """
    n = arch.qubits
    psi = sv.zero_state(len(x), n)
    t = theta.reshape(theta.shape[:-1] + (arch.layers, n, 2))
    for layer in range(arch.layers):
        for q in range(n):
            psi = sv.apply_1q(psi, sv.ry(x[:, q]), q, n)
            psi = sv.apply_1q(psi, sv.ry(t[..., layer, q, 0]), q, n)
            psi = sv.apply_1q(psi, sv.rz(t[..., layer, q, 1]), q, n)
        for a, b in arch.ring():
            psi = sv.apply_cz(psi, a, b, n)
    if observable == "global":
        return sv.expval_parity(psi, n)
    return sv.expval_z(psi, 0, n)


def parameter_shift_gradient(
    arch: Architecture, theta: np.ndarray, x: np.ndarray, observable: str = "local"
) -> np.ndarray:
    """d<Z_0>/d theta_p for every sample and parameter: shape (B, P).

    Two extra circuits per parameter (theta_p +- pi/2), all 2 P B of them run
    as one batch.
    """
    b, p = len(x), len(theta)
    shifts = np.concatenate([np.eye(p), -np.eye(p)]) * (np.pi / 2)  # (2P, P)
    thetas = np.repeat(theta[None, :] + shifts, b, axis=0)  # (2P * B, P)
    xs = np.tile(x, (2 * p, 1))
    values = expectation(arch, thetas, xs, observable).reshape(2 * p, b)
    return (0.5 * (values[:p] - values[p:])).T


def circuit(arch: Architecture, theta: np.ndarray, x: np.ndarray):
    """The same model as a Qiskit circuit, for one input x (used to test the simulator)."""
    from qiskit import QuantumCircuit

    n = arch.qubits
    t = theta.reshape(arch.layers, n, 2)
    qc = QuantumCircuit(n)
    for layer in range(arch.layers):
        for q in range(n):
            qc.ry(x[q], q)
            qc.ry(t[layer, q, 0], q)
            qc.rz(t[layer, q, 1], q)
        for a, b in arch.ring():
            qc.cz(a, b)
    return qc


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


@dataclass
class TrainResult:
    theta: np.ndarray
    scale: float
    offset: float
    losses: list[float]


def train(
    arch: Architecture,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int = 60,
    lr: float = 0.05,
    seed: int = 0,
) -> TrainResult:
    """Full-batch Adam on the cross-entropy, quantum gradients by parameter shift."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-np.pi, np.pi, arch.n_params) * 0.1
    params = np.concatenate([theta, [1.0, 0.0]])  # theta..., scale, offset
    m, v = np.zeros_like(params), np.zeros_like(params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    losses = []
    for step in range(1, epochs + 1):
        theta, s, c = params[:-2], params[-2], params[-1]
        z = expectation(arch, theta, x)
        p = _sigmoid(s * z + c)
        losses.append(float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))))
        r = (p - y) / len(y)  # d loss / d logit, per sample
        g_theta = (r * s) @ parameter_shift_gradient(arch, theta, x)
        grad = np.concatenate([g_theta, [r @ z, r.sum()]])
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad**2
        params = params - lr * (m / (1 - b1**step)) / (np.sqrt(v / (1 - b2**step)) + eps)
    return TrainResult(params[:-2], float(params[-2]), float(params[-1]), losses)


def decision_function(arch: Architecture, result: TrainResult, x: np.ndarray) -> np.ndarray:
    return result.scale * expectation(arch, result.theta, x) + result.offset
