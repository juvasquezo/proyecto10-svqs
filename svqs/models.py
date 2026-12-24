"""Hamiltonianos, circuitos de Trotter, ansatz y estados iniciales.

Los ansatz y los parámetros que dan la identidad se tomaron del código publicado
por los autores (github.com/sPark9144/svqs-fid-lb) para replicar fielmente el paper.
"""
import numpy as np
import jax.numpy as jnp

from .sim import (CX, HAD, basis_state, fixed, fuse, pauli_rotation, rx, rz, u3,
                  apply_ops, ops_unitary)


def dense_step(n, ops):
    """Convierte un paso de Trotter (sin parámetros) en una sola compuerta densa de n qubits."""
    U = ops_unitary(n, ops)
    return [(tuple(range(n)), fixed(U))]


# =================================================================== Hamiltonianos
# Un Hamiltoniano se describe como una lista de "grupos" de términos que conmutan
# entre sí. Cada término es (coef, {qubit: 'X'|'Y'|'Z'}) y H = sum coef * P.
def tfim(n, J=1.0, g=1.0, h=1.0):
    """Ising con campo transversal y longitudinal, Ec. (13) del paper:
    H = -J sum X_j X_{j+1} - g sum Z_j - h sum X_j.
    (En el código de los autores el campo en Z se llama b y el campo en X se llama g;
    con g = h = 1 no hay diferencia.)"""
    Zs = [(-g, {j: "Z"}) for j in range(n)]
    XXs = [(-J, {j: "X", j + 1: "X"}) for j in range(n - 1)]
    Xs = [(-h, {j: "X"}) for j in range(n)]
    return [Zs, XXs, Xs]


def heisenberg_field(n, Jx=1.0, Jy=1.0, Jz=1.0, hx=0.0, hz=0.0):
    """Cadena de Heisenberg XYZ con campos: H = -sum (Jx XX + Jy YY + Jz ZZ) - hx sum X - hz sum Z."""
    groups = []
    if hz:
        groups.append([(-hz, {j: "Z"}) for j in range(n)])
    for J, s in ((Jx, "X"), (Jy, "Y"), (Jz, "Z")):
        if J:
            groups.append([(-J, {j: s, j + 1: s}) for j in range(n - 1)])
    if hx:
        groups.append([(-hx, {j: "X"}) for j in range(n)])
    return groups


def term_op(coef, paulis, angle_factor):
    qs = tuple(sorted(paulis))
    mat = pauli_rotation([paulis[q] for q in qs], coef * angle_factor)
    fn = fixed(mat)
    fn.n_cx = 2 if len(qs) == 2 else 0
    return (qs, fn)


def trotter_step_ops(groups, dt):
    """Paso de Trotter de segundo orden con el mismo esquema que los autores:
    G1(dt/2) G2(dt) ... Gk(dt) G1(dt/2), con Gi(t) = exp(-i t sum_{P in Gi} c_P P)."""
    ops = []
    first = groups[0]
    ops += [term_op(c, p, dt / 2) for c, p in first]
    for grp in groups[1:]:
        ops += [term_op(c, p, dt) for c, p in grp]
    ops += [term_op(c, p, dt / 2) for c, p in first]
    return ops


def hamiltonian_matrix(n, groups):
    """Matriz densa de H (para la evolución exacta); orden de qubits = orden de ejes."""
    P = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.diag([1, -1]), "I": np.eye(2)}
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for grp in groups:
        for c, paulis in grp:
            M = np.array([[1.0]])
            for q in range(n):
                M = np.kron(M, P[paulis.get(q, "I")])
            H += c * M
    return H


# ======================================================================== Ansatz
def _u(idx):
    return lambda p: u3(p[idx], p[idx + 1], p[idx + 2])


def _rx(idx):
    return lambda p: rx(p[idx])


def _rz(idx):
    return lambda p: rz(p[idx])


H_FIX = fixed(HAD)
CX_FIX = fixed(CX)


def su4_block(q0, q1, o, sequential=False):
    """Bloque SU(4) de la Fig. 3(a) con 15 parámetros a partir del índice o."""
    ops = [((q0,), _u(o)), ((q1,), _u(o + 3)), ((q0, q1), CX_FIX),
           ((q0,), _rx(o + 6)), ((q1,), _rz(o + 7)),
           ((q0,), H_FIX), ((q0, q1), CX_FIX), ((q0,), H_FIX),
           ((q1,), _rz(o + 8)), ((q0, q1), CX_FIX)]
    if sequential:  # versión de los autores para la cadena de 10 qubits
        ops += [((q0,), fixed(rx(np.pi / 2))), ((q1,), fixed(rx(-np.pi / 2)))]
    ops += [((q0,), _u(o + 9)), ((q1,), _u(o + 12))]
    return ops


def ansatz(name, n, layers=1):
    """Devuelve (ops, n_params, params_identidad)."""
    if name == "su4":
        assert n == 2
        ident = np.array([0., 0., 0., 0., 0., 0., -np.pi / 2, 0., 0., np.pi / 2,
                          -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2])
        return su4_block(0, 1, 0), 15, ident
    if name == "zxz":
        assert n == 2
        ops = []
        for o in (0, 6):
            ops += [((0,), _rz(o)), ((0,), _rx(o + 1)), ((0,), _rz(o + 2)),
                    ((1,), _rz(o + 3)), ((1,), _rx(o + 4)), ((1,), _rz(o + 5)),
                    ((0, 1), CX_FIX)]
        return ops, 12, np.zeros(12)
    if name == "seq_su4":
        ops, o = [], 0
        for _ in range(layers):
            for j in range(n - 1):
                # cada bloque SU(4) se simula como una sola compuerta 4x4 (equivalente)
                ops.append(fuse(su4_block(j, j + 1, o, sequential=True), (j, j + 1)))
                o += 15
        ident = np.zeros(o)
        ident[6::15] = -np.pi / 2
        return ops, o, ident
    raise ValueError(name)


# =========================================================== estados del subespacio
def subspace_basis(n):
    """Base del subespacio del paper: |0...0> y |1...1>."""
    return [basis_state(n, [0] * n), basis_state(n, [1] * n)]


def training_states(basis, which=("0", "1", "+")):
    """Estados de entrenamiento: base {|Psi_i>} y superposiciones |Psi_i^+>."""
    out, labels = [], []
    for w in which:
        if w == "+":
            for i in range(1, len(basis)):
                out.append((basis[0] + basis[i]) / jnp.sqrt(2.0))
                labels.append(f"+{i}")
        else:
            out.append(basis[int(w)])
            labels.append(w)
    return out, labels
