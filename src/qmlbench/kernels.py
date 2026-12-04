"""Quantum kernels: the fidelity kernel and the projected kernel.

The feature map is the ZZ map of Havlicek et al. (2019): repeat `reps` times

    H on every qubit, then exp(i * 2 * [ sum_i phi_i(x) Z-part + sum_(i,j) phi_ij(x) ZZ-part ])

with phi_i = x_i and phi_ij = (pi - x_i)(pi - x_j). In gates this is P(2 phi_i)
on each qubit and CX . P(2 phi_ij) . CX on each pair, exactly Qiskit's
`zz_feature_map`, which the tests compare against. Everything after the
Hadamards is diagonal, so here each layer is applied as one phase per basis
state: fast enough to embed a whole dataset at 12 qubits.

Fidelity kernel   k(x, x') = |<phi(x)|phi(x')>|^2
    On hardware this is the probability of reading all zeros after running
    U(x) then U(x')^dagger, so a finite number of shots gives a noisy estimate.

Projected kernel (Huang et al., 2021)
    k(x, x') = exp(-gamma * sum_q || rho_q(x) - rho_q(x') ||_F^2)
    built from each qubit's reduced state rho_q, which is its Bloch vector.
    Comparing small local pieces instead of whole 2^n-dimensional states is
    what protects it from the concentration problem below.

Bandwidth (Shaydulin and Wild, 2022): scaling the inputs x -> b x before the
feature map. With b = 1 and many qubits, almost every pair of data points maps
to nearly orthogonal states, so the kernel matrix tends to the identity and the
model memorises instead of generalising ("exponential concentration").
"""

from __future__ import annotations

import itertools

import numpy as np

from . import statevector as sv


def pairs(n: int, entanglement: str) -> list[tuple[int, int]]:
    if entanglement == "linear":
        return [(i, i + 1) for i in range(n - 1)]
    if entanglement == "full":
        return list(itertools.combinations(range(n), 2))
    if entanglement == "none":  # a product state: classically easy, the ablation
        return []
    raise ValueError(entanglement)


def zz_states(
    x: np.ndarray, reps: int = 2, bandwidth: float = 1.0, entanglement: str = "linear"
) -> np.ndarray:
    """Statevectors |phi(x)> for a batch of inputs x of shape (B, n)."""
    x = bandwidth * np.atleast_2d(np.asarray(x, dtype=float))
    b, n = x.shape
    bits = (np.arange(2**n)[None, :] >> np.arange(n)[:, None]) & 1  # (n, 2^n)
    angle = 2 * x @ bits  # single-qubit terms: 2 x_i on basis states with bit i set
    for i, j in pairs(n, entanglement):
        parity = bits[i] ^ bits[j]
        angle += 2 * ((np.pi - x[:, i]) * (np.pi - x[:, j]))[:, None] * parity[None, :]
    diag = np.exp(1j * angle)
    psi = sv.zero_state(b, n)
    for _ in range(reps):
        psi = sv.hadamard_all(psi, n)
        psi = psi * diag
    return psi


def fidelity_kernel(states_a: np.ndarray, states_b: np.ndarray) -> np.ndarray:
    return np.abs(states_a.conj() @ states_b.T) ** 2


def projected_kernel(bloch_a: np.ndarray, bloch_b: np.ndarray, gamma: float) -> np.ndarray:
    """exp(-gamma sum_q ||rho_q - rho_q'||_F^2); for qubits ||rho - rho'||_F^2 = |r - r'|^2 / 2."""
    a = bloch_a.reshape(len(bloch_a), -1)
    b = bloch_b.reshape(len(bloch_b), -1)
    d2 = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    return np.exp(-gamma * np.maximum(d2, 0) / 2)


def with_shot_noise(k: np.ndarray, shots: int | None, rng: np.random.Generator, symmetric: bool):
    """Each entry estimated from `shots` runs of the overlap circuit: Binomial(shots, k) / shots.

    The diagonal of a training kernel is exactly 1 (a state's overlap with
    itself needs no circuit). shots=None returns the exact kernel.
    """
    if shots is None:
        return k
    noisy = rng.binomial(shots, np.clip(k, 0, 1)) / shots
    if symmetric:
        noisy = np.triu(noisy, 1)
        noisy = noisy + noisy.T + np.eye(len(k))
    return noisy


def off_diagonal_variance(k: np.ndarray) -> float:
    """Variance of the off-diagonal entries: the concentration diagnostic."""
    mask = ~np.eye(len(k), dtype=bool)
    return float(np.var(k[mask]))
