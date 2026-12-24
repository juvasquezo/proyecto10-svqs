"""Algoritmo iterativo de simulación variacional en subespacio (Sec. II A del paper).

Convención (igual a la del código de los autores): en el paso m se busca
U(phi_m) ~ T(dt)^{-m} restringido al subespacio, de modo que el estado
parametrizado es |Psi_i(phi_m)> = U(phi_m)^dagger |Psi_i>. La fidelidad que entra
en el costo de la Ec. (3) es

    f_i(phi_m) = |<s_i| U(phi_m) T(dt) U(phi_{m-1})^dagger |s_i>|^2,

con s_i recorriendo los 2d-1 estados de entrenamiento {|Psi_i>} U {|Psi_i^+>}.
El costo es C_m = 1 - mean_i f_i.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .sim import apply_ops, inner


def make_fid_fn(ops, trot_ops, states, p2q=0.0):
    """Fidelidades de los estados de entrenamiento. Si p2q > 0 se simula con matriz
    densidad y ruido despolarizante tras cada compuerta de 2 qubits (solo n = 2)."""
    S = jnp.stack(states)
    if p2q > 0:
        from .sim import noisy_channel_rho

        def fids_noisy(params, params_prev):
            def one(s):
                v = s.reshape(-1)
                rho = jnp.outer(v, jnp.conj(v))
                rho = noisy_channel_rho(rho, ops, params_prev, 2, p2q, dagger=True)
                rho = noisy_channel_rho(rho, trot_ops, None, 2, p2q)
                rho = noisy_channel_rho(rho, ops, params, 2, p2q)
                return jnp.real(jnp.vdot(v, rho @ v))
            return jax.vmap(one)(S)
        return jax.jit(fids_noisy)

    def fids(params, params_prev):
        def one(s):
            psi = apply_ops(s, ops, params_prev, dagger=True)
            psi = apply_ops(psi, trot_ops)
            psi = apply_ops(psi, ops, params)
            return jnp.abs(inner(s, psi)) ** 2
        return jax.vmap(one)(S)

    return jax.jit(fids)


# ------------------------------------------------- optimización secuencial (NFT)
def _make_nft_eval(fid_fn):
    def three(params, params_prev, j):
        shift = jnp.zeros_like(params).at[j].set(np.pi / 2)
        P = jnp.stack([params, params + shift, params - shift])
        return jax.vmap(lambda p: fid_fn(p, params_prev))(P)
    return jax.jit(three)


def nft_minimize(fid_fn, params, params_prev, tol=1e-3, max_sweeps=40,
                 shots=None, rng=None, three=None):
    """Sequential minimal optimization (Nakanishi, Fujii y Todo 2020), como en el
    código de los autores: cada parámetro se fija en el máximo exacto de la
    sinusoide que describe el promedio de fidelidades, usando 3 evaluaciones.
    Criterio de parada: cambio del promedio de fidelidad entre barridos <= tol."""
    three = three or _make_nft_eval(fid_fn)
    params = jnp.array(params)
    n = params.shape[0]
    prev_c, n_evals = None, 0
    for sweep in range(max_sweeps):
        for j in range(n):
            f = np.asarray(three(params, params_prev, j))
            if shots:
                f = rng.binomial(shots, np.clip(f, 0, 1)) / shots
            n_evals += 3 * f.shape[1]
            c0, cp, cm = f.mean(axis=1)
            if j == 0:
                if prev_c is not None and abs(prev_c - c0) <= tol:
                    return params, sweep, n_evals
                prev_c = c0
            a3 = (cp + cm) / 2
            if np.hypot(c0 - a3, cm - a3) > 0:
                new = params[j] - np.arctan2((cm - cp) / 2, c0 - a3)
                params = params.at[j].set(new)
    return params, max_sweeps, n_evals


# ----------------------------------------------------------------------- SGD
_SGD_CACHE = {}


def _sgd_chunk(fid_fn, lr, chunk):
    key = (id(fid_fn), lr, chunk)
    if key not in _SGD_CACHE:
        opt = optax.sgd(lr)

        def run(p, s, prev):
            vg = jax.value_and_grad(lambda q: 1 - jnp.mean(fid_fn(q, prev)))

            def body(carry, _):
                p, s = carry
                c, g = vg(p)
                upd, s = opt.update(g, s, p)
                return (optax.apply_updates(p, upd), s), c
            (p, s), cs = jax.lax.scan(body, (p, s), None, length=chunk)
            return p, s, cs
        _SGD_CACHE[key] = (opt, jax.jit(run))
    return _SGD_CACHE[key]


def sgd_minimize(fid_fn, params, params_prev, lr=0.1, max_steps=500, tol=1e-7, chunk=500):
    """Descenso de gradiente estocástico de Optax (lr = 0.1), como en la Sec. III B.
    Los pasos se ejecutan en bloques de `chunk` (compilados con lax.scan); se detiene
    cuando el costo cambia menos que `tol` entre dos pasos consecutivos."""
    opt, run = _sgd_chunk(fid_fn, lr, chunk)
    state = opt.init(params)
    steps = 0
    while steps < max_steps:
        params, state, cs = run(params, state, params_prev)
        steps += chunk
        cs = np.asarray(cs)
        if abs(cs[-1] - cs[-2]) < tol:
            break
    return params, steps


# ------------------------------------------------------------ bucle principal
def run_svqs(ops, ident, trot_ops, train_states, n_steps, optimizer="nft",
             seed=0, shots=None, p2q=0.0, verbose=True, **opt_kw):
    """Ejecuta el algoritmo para m = 1..n_steps.

    Devuelve un dict con:
      params[m]      parámetros óptimos phi_m (params[0] = identidad)
      f_exact[m-1,i] fidelidad exacta del estado de entrenamiento i en el paso m
      f_est[m-1,i]   la misma fidelidad estimada con `shots` disparos (si shots)
    """
    rng = np.random.default_rng(seed)
    exact_fn = make_fid_fn(ops, trot_ops, train_states)
    fid_fn = make_fid_fn(ops, trot_ops, train_states, p2q) if p2q > 0 else exact_fn
    three = _make_nft_eval(fid_fn) if optimizer == "nft" else None
    params = [jnp.array(ident, dtype=jnp.float64)]
    f_exact, f_est, iters = [], [], []
    t0 = time.time()
    for m in range(1, n_steps + 1):
        prev = params[-1]
        if optimizer == "nft":
            p, it, _ = nft_minimize(fid_fn, prev, prev, shots=shots, rng=rng,
                                    three=three, **opt_kw)
        else:
            p, it = sgd_minimize(fid_fn, prev, prev, **opt_kw)
        fe = np.asarray(exact_fn(p, prev))  # fidelidad ideal (sin ruido)
        params.append(p)
        f_exact.append(fe)
        iters.append(it)
        if shots:  # lo que "mediría" el experimento con ruido de disparos (y de compuertas)
            fm = np.asarray(fid_fn(p, prev))
            f_est.append(rng.binomial(shots, np.clip(fm, 0, 1)) / shots)
        if verbose:
            print(f"  paso {m:2d}: iter={it:4d}  fidelidades={np.round(fe, 5)}  "
                  f"({time.time() - t0:.1f}s)", flush=True)
    out = {"params": [np.asarray(p) for p in params], "f_exact": np.array(f_exact),
           "iters": np.array(iters)}
    if shots:
        out["f_est"] = np.array(f_est)
    return out


# --------------------------------------------------------------- evaluación
def overlap_matrices(ops, trot_ops, basis, params_list):
    """G_m[i, j] = <Psi_i(phi_m) | T^m Psi_j> = <Psi_i| U(phi_m) T^m |Psi_j>.

    Para un estado c = sum_j c_j |Psi_j>, la fidelidad entre el estado
    parametrizado y el estado de Trotter es |c^dagger G_m c|^2."""
    evolve = jax.jit(lambda s: apply_ops(s, trot_ops))
    Ustate = jax.jit(lambda s, p: apply_ops(s, ops, p))
    targets = list(basis)
    Gs = []
    for m, p in enumerate(params_list):
        if m > 0:
            targets = [evolve(t) for t in targets]
        out = [Ustate(t, jnp.asarray(p)) for t in targets]
        G = np.array([[complex(inner(bi, oj)) for oj in out] for bi in basis])
        Gs.append(G)
    return np.array(Gs)


def fidelities_from_G(Gs, coeffs):
    """coeffs: (K, d) estados normalizados. Devuelve (n_steps+1, K)."""
    C = np.asarray(coeffs)
    amp = np.einsum("ki,mij,kj->mk", C.conj(), Gs, C)
    return np.abs(amp) ** 2


def haar_subspace(d, K, rng):
    z = rng.normal(size=(K, d)) + 1j * rng.normal(size=(K, d))
    return z / np.linalg.norm(z, axis=1, keepdims=True)
