"""The numpy simulator against Qiskit, gate by gate and circuit by circuit."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import SparsePauliOp, Statevector, partial_trace

from qmlbench import statevector as sv
from qmlbench.kernels import zz_states
from qmlbench.vqc import Architecture, circuit, expectation, parameter_shift_gradient

RNG = np.random.default_rng(0)


def random_state(n):
    v = RNG.standard_normal(2**n) + 1j * RNG.standard_normal(2**n)
    return v / np.linalg.norm(v)


@pytest.mark.parametrize("q", [0, 1, 2])
@pytest.mark.parametrize("gate", ["h", "ry", "rz", "p"])
def test_single_qubit_gates(gate, q):
    n, angle = 3, 0.7
    psi = random_state(n)
    qc = QuantumCircuit(n)
    qc.initialize(psi)
    if gate == "h":
        qc.h(q)
        m = sv.h()
    elif gate == "ry":
        qc.ry(angle, q)
        m = sv.ry(angle)
    elif gate == "rz":
        qc.rz(angle, q)
        m = sv.rz(angle)
    else:
        qc.p(angle, q)
        m = sv.phase(angle)
    ours = sv.apply_1q(psi[None, :], m, q, n)[0]
    assert np.allclose(ours, Statevector(qc).data)


def test_per_sample_gates_match_one_at_a_time():
    n, angles = 3, np.array([0.1, 1.2, 2.3])
    psi = np.stack([random_state(n) for _ in angles])
    batched = sv.apply_1q(psi, sv.ry(angles), 1, n)
    for i, a in enumerate(angles):
        assert np.allclose(batched[i], sv.apply_1q(psi[i : i + 1], sv.ry(a), 1, n)[0])


def test_two_qubit_gates():
    n = 3
    psi = random_state(n)
    for name, ours in (
        ("cz", sv.apply_cz(psi[None], 0, 2, n)),
        ("cx", sv.apply_cx(psi[None], 2, 0, n)),
    ):
        qc = QuantumCircuit(n)
        qc.initialize(psi)
        qc.cz(0, 2) if name == "cz" else qc.cx(2, 0)
        assert np.allclose(ours[0], Statevector(qc).data), name


@pytest.mark.parametrize(("n", "entanglement"), [(2, "linear"), (3, "full"), (5, "linear")])
def test_zz_feature_map_matches_qiskit(n, entanglement):
    x = RNG.uniform(0, 2 * np.pi, (4, n))
    ours = zz_states(x, reps=2, entanglement=entanglement)
    for i in range(len(x)):
        qc = zz_feature_map(n, reps=2, entanglement=entanglement).assign_parameters(x[i])
        assert abs(np.vdot(Statevector(qc).data, ours[i])) ** 2 == pytest.approx(1, abs=1e-10)


def test_bloch_vectors_match_partial_trace():
    n = 4
    x = RNG.uniform(0, np.pi, (1, n))
    state = Statevector(zz_feature_map(n, reps=2, entanglement="linear").assign_parameters(x[0]))
    ours = sv.bloch_vectors(zz_states(x), n)[0]
    for q in range(n):
        rho = partial_trace(state, [i for i in range(n) if i != q]).data
        expected = [2 * rho[0, 1].real, -2 * rho[0, 1].imag, (rho[0, 0] - rho[1, 1]).real]
        assert np.allclose(ours[q], expected)


@pytest.mark.parametrize(("n", "layers"), [(1, 2), (2, 3), (4, 2)])
def test_variational_circuit_matches_qiskit(n, layers):
    arch = Architecture(n, layers)
    theta = RNG.uniform(-np.pi, np.pi, arch.n_params)
    x = RNG.uniform(0, np.pi, (3, n))
    for observable, pauli in (("local", "I" * (n - 1) + "Z"), ("global", "Z" * n)):
        ours = expectation(arch, theta, x, observable)
        ref = [
            Statevector(circuit(arch, theta, xi)).expectation_value(SparsePauliOp(pauli)).real
            for xi in x
        ]
        assert np.allclose(ours, ref)


def test_parameter_shift_is_exact():
    arch = Architecture(3, 2)
    theta = RNG.uniform(-np.pi, np.pi, arch.n_params)
    x = RNG.uniform(0, np.pi, (4, 3))
    grad = parameter_shift_gradient(arch, theta, x)
    h = 1e-6
    for p in range(arch.n_params):
        e = np.zeros_like(theta)
        e[p] = h
        fd = (expectation(arch, theta + e, x) - expectation(arch, theta - e, x)) / (2 * h)
        assert np.allclose(grad[:, p], fd, atol=1e-7)
