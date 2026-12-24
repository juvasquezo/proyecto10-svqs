"""Simulador de vector de estado mínimo (JAX) para circuitos de pocos qubits.

Convención: el estado de n qubits se guarda como un tensor de forma (2,)*n,
donde el eje q corresponde al qubit q. Una compuerta de 2 qubits sobre (q1, q2)
es una matriz 4x4 en la base |a b>, con a = estado de q1 y b = estado de q2.

Un circuito es una lista de operaciones (qubits, fn), donde fn(params) devuelve
la matriz de la compuerta (fija o parametrizada).
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# ----------------------------------------------------------------- compuertas
I2 = jnp.eye(2, dtype=jnp.complex128)
PX = jnp.array([[0, 1], [1, 0]], dtype=jnp.complex128)
PY = jnp.array([[0, -1j], [1j, 0]], dtype=jnp.complex128)
PZ = jnp.array([[1, 0], [0, -1]], dtype=jnp.complex128)
HAD = jnp.array([[1, 1], [1, -1]], dtype=jnp.complex128) / jnp.sqrt(2.0)
CX = jnp.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
               dtype=jnp.complex128)
PAULI = {"I": I2, "X": PX, "Y": PY, "Z": PZ}


def u3(t, p, l):
    """Compuerta U(theta, phi, lambda) con la convención de Qiskit."""
    c, s = jnp.cos(t / 2), jnp.sin(t / 2)
    return jnp.array([[c, -jnp.exp(1j * l) * s],
                      [jnp.exp(1j * p) * s, jnp.exp(1j * (p + l)) * c]])


def rx(t):
    c, s = jnp.cos(t / 2), jnp.sin(t / 2)
    return jnp.array([[c, -1j * s], [-1j * s, c]])


def rz(t):
    return jnp.array([[jnp.exp(-0.5j * t), 0], [0, jnp.exp(0.5j * t)]])


def pauli_rotation(paulis, angle):
    """exp(-i * angle * P) con P = producto tensorial de las Paulis dadas."""
    P = PAULI[paulis[0]]
    for s in paulis[1:]:
        P = jnp.kron(P, PAULI[s])
    return jnp.cos(angle) * jnp.eye(P.shape[0]) - 1j * jnp.sin(angle) * P


# ------------------------------------------------------- operaciones de circuito
def fixed(mat):
    return lambda params: mat


def apply_gate(psi, G, qubits):
    k = len(qubits)
    G = G.reshape((2,) * (2 * k))
    psi = jnp.tensordot(G, psi, axes=(list(range(k, 2 * k)), list(qubits)))
    return jnp.moveaxis(psi, list(range(k)), list(qubits))


def apply_ops(psi, ops, params=None, dagger=False):
    """Aplica la lista de operaciones. Con dagger=True aplica el adjunto del circuito."""
    seq = reversed(ops) if dagger else ops
    for qubits, fn in seq:
        G = fn(params)
        if dagger:
            G = jnp.conj(G).T
        psi = apply_gate(psi, G, qubits)
    return psi


def basis_state(n, bits):
    psi = jnp.zeros((2,) * n, dtype=jnp.complex128)
    return psi.at[tuple(bits)].set(1.0)


def inner(a, b):
    """<a|b>."""
    return jnp.vdot(a.reshape(-1), b.reshape(-1))


def ops_unitary(n, ops, params=None):
    """Matriz unitaria completa (2^n x 2^n) de un circuito; solo para n pequeño."""
    dim = 2 ** n
    cols = []
    for k in range(dim):
        e = jnp.zeros(dim, dtype=jnp.complex128).at[k].set(1.0).reshape((2,) * n)
        cols.append(apply_ops(e, ops, params).reshape(-1))
    return jnp.stack(cols, axis=1)


def fuse(ops, qubits):
    """Fusiona una secuencia de compuertas que actúan solo sobre `qubits` en una
    sola compuerta (más rápido de simular; mismo resultado)."""
    qubits = tuple(qubits)
    local = [(tuple(qubits.index(q) for q in qs), fn) for qs, fn in ops]
    k = len(qubits)
    return (qubits, lambda params: ops_unitary(k, local, params))


# ------------------------------------------------- matriz densidad (ruido, n=2)
def noisy_channel_rho(rho, ops, params, n, p2q, dagger=False):
    """Evoluciona una matriz densidad (2^n x 2^n) aplicando cada compuerta y, tras
    cada compuerta de 2 qubits, un canal despolarizante de 2 qubits con prob. p2q.
    Implementado solo para n = 2 (el canal actúa sobre todo el registro)."""
    assert n == 2
    seq = reversed(ops) if dagger else ops
    dim = 4
    for qubits, fn in seq:
        G = fn(params)
        if dagger:
            G = jnp.conj(G).T
        U = _embed(G, qubits, n)
        rho = U @ rho @ jnp.conj(U).T
        if len(qubits) == 2 and p2q > 0:
            # una rotación de Pauli de 2 qubits equivale a 2 CNOT en hardware
            p = 1 - (1 - p2q) ** getattr(fn, "n_cx", 1)
            rho = (1 - p) * rho + p * jnp.eye(dim) / dim
    return rho


def _embed(G, qubits, n):
    ops = [(tuple(qubits), fixed(G))]
    return ops_unitary(n, ops)
