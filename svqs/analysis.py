"""Evaluación de un entrenamiento: fidelidades reales, cotas y verificación."""
import numpy as np

from .bounds import SDPBound, prop1_bound, standard_constraint_states
from .training import fidelities_from_G, haar_subspace, overlap_matrices


def label_coeffs(label, d):
    if label.startswith("+"):
        a = np.zeros(d, complex)
        a[0] = a[int(label[1:])] = 1
        return a / np.sqrt(2)
    return np.eye(d, dtype=complex)[int(label)]


def analyze(run, ops, trot_ops, basis, labels, n_random=500, n_sdp=200, seed=0,
            use_estimated=False, sdp_every=1, train_labels=None):
    """Calcula:
      fid_train[m, i]   fidelidad real de cada estado de entrenamiento con T^m |s_i>
      lb_train[m, i]    cota de la Proposición 1 para cada estado de entrenamiento
      fid_rand[m, k]    fidelidad real de estados aleatorios (Haar) del subespacio
      lb_rand[m, k]     cota SDP (Teorema 1) para los primeros n_sdp estados aleatorios
    Si use_estimated=True, las cotas se calculan con las fidelidades *estimadas*
    (disparos/ruido), como se haría en un experimento real."""
    d = len(basis)
    rng = np.random.default_rng(seed)
    Gs = overlap_matrices(ops, trot_ops, basis, run["params"])
    C_train = np.array([label_coeffs(l, d) for l in labels])
    fid_train = fidelities_from_G(Gs, C_train)
    f_steps = run["f_est"] if use_estimated else run["f_exact"]
    train_labels = list(train_labels or labels)
    nan = np.full(len(run["params"]), np.nan)
    lb_train = np.stack([prop1_bound(f_steps[:, train_labels.index(l)])
                         if l in train_labels else nan for l in labels], 1)
    C_rand = haar_subspace(d, n_random, rng)
    fid_rand = fidelities_from_G(Gs, C_rand)
    out = {"Gs": Gs, "fid_train": fid_train, "lb_train": lb_train,
           "fid_rand": fid_rand, "labels": labels}
    std = [f"{i}" for i in range(d)] + [f"+{i}" for i in range(1, d)]
    if n_sdp and all(s in labels for s in std):
        order = [labels.index(s) for s in std]
        sdp = SDPBound(d, standard_constraint_states(d))
        n_steps = len(run["params"])
        lb_rand = np.full((n_steps, n_sdp), np.nan)
        for m in range(0, n_steps, sdp_every):
            L = lb_train[m, order]
            for k in range(n_sdp):
                lb_rand[m, k] = sdp.solve(C_rand[k], L)
        if (n_steps - 1) % sdp_every:
            m = n_steps - 1
            for k in range(n_sdp):
                lb_rand[m, k] = sdp.solve(C_rand[k], lb_train[m, order])
        out["lb_rand"] = lb_rand
    return out


def summary(an, tol=1e-6):
    """Números clave en t final + conteo de violaciones de las cotas."""
    ft, lt, fr = an["fid_train"], an["lb_train"], an["fid_rand"]
    s = {
        "fid_train_final": dict(zip(an["labels"], ft[-1].round(5).tolist())),
        "lb_train_final": dict(zip(an["labels"], lt[-1].round(5).tolist())),
        "min_fid_train_all_t": float(ft.min()),
        "min_fid_rand_final": float(fr[-1].min()),
        "mean_fid_rand_final": float(fr[-1].mean()),
        "prop1_violations": int(np.sum(ft < lt - tol)),
        "prop1_checks": int(ft.size),
        "prop1_max_violation": float(np.max(np.maximum(lt - ft, 0))),
    }
    if "lb_rand" in an:
        lr = an["lb_rand"]
        k = lr.shape[1]
        mask = ~np.isnan(lr)
        diff = lr - fr[:, :k]
        s.update({
            "sdp_violations": int(np.sum((diff > tol) & mask)),
            "sdp_checks": int(mask.sum()),
            "sdp_max_violation": float(np.nanmax(np.maximum(diff, 0))),
            "sdp_min_bound_final": float(np.nanmin(lr[-1])),
            "sdp_mean_gap_final": float(np.nanmean(fr[-1, :k] - lr[-1])),
        })
    return s
