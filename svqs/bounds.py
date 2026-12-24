"""Cotas inferiores de fidelidad (Sec. II B del paper).

* Proposición 1: a partir de las fidelidades por paso f_{i,j} obtenidas en el
  entrenamiento, F_i(m) >= cos^2( min( sum_{j<=m} arccos sqrt(f_{i,j}), pi/2 ) ).
* Teorema 1: relajación SDP del QCQP de la Ec. (6) para un estado arbitrario
  |Psi> = sum_i c_i |Psi_i> del subespacio.

Notación del SDP. Sea f_{kq} = <Phi_k|Psi_q> (Phi = estados parametrizados,
Psi = estados objetivo, ambos ortonormales) con el índice compuesto kq = k*d + q.
Para un estado con coeficientes a, <Phi_a|Psi_a> = sum_{kq} a_k^* a_q f_{kq}
= w(a)^T f con w(a) = conj(a) (x) a. Por lo tanto
    |<Phi_a|Psi_a>|^2 = Tr[ M(a) F ],  M(a) = conj(w) w^T,  F = f f^dagger.
Restricciones: L <= Tr[M(a) F] <= 1 para cada estado de entrenamiento, y
sum_k F_{kγ,kγ} <= 1 (desigualdad de Bessel, matriz C^Nor_γ del paper).
"""
import cvxpy as cp
import numpy as np


def prop1_bound(f_steps):
    """f_steps: (n_steps,) fidelidades por paso de un estado. Devuelve (n_steps+1,)."""
    ang = np.cumsum(np.arccos(np.sqrt(np.clip(f_steps, 0, 1))))
    return np.concatenate([[1.0], np.cos(np.minimum(ang, np.pi / 2)) ** 2])


def M_of(a):
    a = np.asarray(a, dtype=complex)
    w = np.kron(a.conj(), a)
    return np.outer(w.conj(), w)


class SDPBound:
    """SDP de la Ec. (10) (más restricciones opcionales como la Ec. 11).

    constraint_states: lista de vectores de coeficientes a (estados de entrenamiento).
    Se construye una sola vez; luego `solve(c, lower_values)` es rápido."""

    def __init__(self, d, constraint_states):
        self.d = d
        D = d * d
        self.F = cp.Variable((D, D), hermitian=True)
        self.Mobj_r = cp.Parameter((D, D), symmetric=True)
        self.Mobj_i = cp.Parameter((D, D))
        self.L = cp.Parameter(len(constraint_states))
        cons = [self.F >> 0]
        for k, a in enumerate(constraint_states):
            val = cp.real(cp.trace(M_of(a) @ self.F))
            cons += [val >= self.L[k], val <= 1]
        for g in range(d):
            idx = [k * d + g for k in range(d)]
            cons.append(cp.real(sum(self.F[i, i] for i in idx)) <= 1)
        # Tr[M F] con M, F hermíticas = Tr[Re M Re F] - Tr[Im M Im F]
        obj = cp.trace(self.Mobj_r @ cp.real(self.F)) - cp.trace(self.Mobj_i @ cp.imag(self.F))
        self.prob = cp.Problem(cp.Minimize(obj), cons)

    def solve(self, c, lower_values):
        M = M_of(c)
        self.Mobj_r.value = np.real(M + M.conj().T) / 2
        self.Mobj_i.value = np.imag(M)
        L = np.asarray(lower_values, dtype=float)
        if np.all(L >= 1 - 1e-12):  # entrenamiento perfecto: F = 1 para todo el subespacio
            return 1.0
        # L = 1 exacto vuelve el problema degenerado (sin punto interior); se relaja 1e-9
        self.L.value = np.minimum(L, 1 - 1e-9)
        try:
            self.prob.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            self.prob.solve(solver=cp.SCS, eps=1e-9)
        return min(1.0, max(0.0, float(self.prob.value)))


def plus_state(d, i, sign=+1):
    a = np.zeros(d, dtype=complex)
    a[0], a[i] = 1, sign
    return a / np.sqrt(2)


def standard_constraint_states(d, with_minus=False):
    """{|Psi_i>} U {|Psi_i^+>} (y opcionalmente {|Psi_i^->})."""
    states = [np.eye(d)[i].astype(complex) for i in range(d)]
    states += [plus_state(d, i) for i in range(1, d)]
    if with_minus:
        states += [plus_state(d, i, -1) for i in range(1, d)]
    return states
