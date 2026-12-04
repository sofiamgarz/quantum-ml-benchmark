"""A small batched statevector simulator in numpy.

Machine learning needs the same circuit run on hundreds of data points with
different input angles. Qiskit simulates one circuit at a time; here a whole
batch of states is one array of shape (batch, 2^n) and every gate is applied to
all of them at once. The tests check every gate and every circuit built from
them against Qiskit's Statevector.

Qubit order follows Qiskit (little-endian): basis index i has qubit q in bit q,
so qubit 0 is the rightmost bit of |q_{n-1} ... q_1 q_0>.
"""

from __future__ import annotations

import numpy as np


def zero_state(batch: int, n: int) -> np.ndarray:
    psi = np.zeros((batch, 2**n), dtype=complex)
    psi[:, 0] = 1.0
    return psi


def apply_1q(psi: np.ndarray, gate: np.ndarray, q: int, n: int) -> np.ndarray:
    """Apply a 2x2 gate, either one matrix for all (shape (2, 2)) or one per sample (B, 2, 2).

    With the state viewed as (B, 2^(n-1-q), 2, 2^q), the middle axis is qubit q,
    so the gate mixes the two slices a0 = t[:, :, 0] and a1 = t[:, :, 1].
    """
    b = psi.shape[0]
    t = psi.reshape(b, 2 ** (n - 1 - q), 2, 2**q)
    a0, a1 = t[:, :, 0, :], t[:, :, 1, :]
    if gate.ndim == 2:
        g = gate
        new0 = g[0, 0] * a0 + g[0, 1] * a1
        new1 = g[1, 0] * a0 + g[1, 1] * a1
    else:
        g = gate[:, :, :, None, None]  # broadcast over the two remaining axes
        new0 = g[:, 0, 0] * a0 + g[:, 0, 1] * a1
        new1 = g[:, 1, 0] * a0 + g[:, 1, 1] * a1
    return np.stack([new0, new1], axis=2).reshape(b, 2**n)


def _bits(n: int, q: int) -> np.ndarray:
    return (np.arange(2**n) >> q) & 1


def apply_diagonal(psi: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """Multiply by a diagonal gate given as (2^n,) or per-sample (B, 2^n) phases."""
    return psi * phases


def apply_cz(psi: np.ndarray, q1: int, q2: int, n: int) -> np.ndarray:
    sign = 1 - 2 * (_bits(n, q1) & _bits(n, q2))
    return psi * sign


def apply_cx(psi: np.ndarray, control: int, target: int, n: int) -> np.ndarray:
    idx = np.arange(2**n)
    flipped = np.where(_bits(n, control) == 1, idx ^ (1 << target), idx)
    return psi[:, flipped]


def h() -> np.ndarray:
    return np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def ry(theta) -> np.ndarray:
    """RY(theta) = exp(-i theta Y / 2); theta scalar -> (2, 2), array (B,) -> (B, 2, 2)."""
    c, s = np.cos(np.asarray(theta) / 2), np.sin(np.asarray(theta) / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)


def rz(theta) -> np.ndarray:
    """RZ(theta) = exp(-i theta Z / 2)."""
    t = np.asarray(theta)
    zero = np.zeros_like(t, dtype=complex)
    return np.stack(
        [np.stack([np.exp(-0.5j * t), zero], -1), np.stack([zero, np.exp(0.5j * t)], -1)], -2
    )


def phase(lam) -> np.ndarray:
    """P(lambda) = diag(1, e^(i lambda))."""
    t = np.asarray(lam)
    one, zero = np.ones_like(t, dtype=complex), np.zeros_like(t, dtype=complex)
    return np.stack([np.stack([one, zero], -1), np.stack([zero, np.exp(1j * t)], -1)], -2)


def expval_z(psi: np.ndarray, q: int, n: int) -> np.ndarray:
    """<Z_q> for every state in the batch."""
    z = 1 - 2 * _bits(n, q)
    return (np.abs(psi) ** 2) @ z


def expval_parity(psi: np.ndarray, n: int) -> np.ndarray:
    """<Z x Z x ... x Z> on all qubits: a global observable."""
    parity = np.ones(2**n)
    for q in range(n):
        parity = parity * (1 - 2 * _bits(n, q))
    return (np.abs(psi) ** 2) @ parity


def hadamard_all(psi: np.ndarray, n: int) -> np.ndarray:
    """H on every qubit (a fast Walsh-Hadamard transform, n passes over the state)."""
    for q in range(n):
        psi = apply_1q(psi, h(), q, n)
    return psi


def bloch_vectors(psi: np.ndarray, n: int) -> np.ndarray:
    """(<X_q>, <Y_q>, <Z_q>) for every qubit: shape (B, n, 3). The one-qubit reduced states."""
    b = psi.shape[0]
    out = np.empty((b, n, 3))
    for q in range(n):
        t = psi.reshape(b, 2 ** (n - 1 - q), 2, 2**q)
        a0, a1 = t[:, :, 0, :].reshape(b, -1), t[:, :, 1, :].reshape(b, -1)
        rho01 = np.sum(a0 * a1.conj(), axis=1)  # <0|rho|1>
        out[:, q, 0] = 2 * rho01.real
        out[:, q, 1] = -2 * rho01.imag
        out[:, q, 2] = np.sum(np.abs(a0) ** 2 - np.abs(a1) ** 2, axis=1)
    return out
