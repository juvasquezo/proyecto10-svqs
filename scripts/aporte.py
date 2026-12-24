"""Aporte propio: ¿sigue siendo válida la cota al cambiar el Hamiltoniano?

Parte A. Barrido de Hamiltonianos (2 qubits, subespacio {|00>,|11>}, t = 1, dt = 0.1):
         se entrena el PQC y se verifica la Proposición 1 (estados de entrenamiento)
         y el Teorema 1 (SDP, 200 estados aleatorios por paso). Se mide además qué
         tan ajustada es la cota (brecha fidelidad real - cota).
Parte B. La cota garantiza la fidelidad respecto a la evolución de *Trotter*. Se
         compara con la evolución *exacta* e^{-iHt}: cuando el error de Trotter es
         grande, la "cota" deja de valer para la dinámica física.
Parte C. En un experimento las f_{i,j} se *estiman* con disparos. Se mide la tasa de
         violación de la cota cuando se usan las estimaciones directamente, y se
         propone corregirla con una cota de confianza de Hoeffding.
"""
import os

import numpy as np
import scipy.linalg as sl
from common import RES, SEED, plt, save_json, savefig

from svqs.analysis import analyze, summary
from svqs.bounds import SDPBound, prop1_bound, standard_constraint_states
from svqs.models import (ansatz, hamiltonian_matrix, heisenberg_field, subspace_basis,
                         tfim, training_states, trotter_step_ops)
from svqs.sim import ops_unitary
from svqs.training import run_svqs

N, T_TOTAL, N_STEPS = 2, 1.0, 10
DT = T_TOTAL / N_STEPS
TIMES = np.linspace(0, T_TOTAL, N_STEPS + 1)

HAMS = {
    "TFIM $g=h=1$ (paper)": tfim(N, 1, 1, 1),
    "TFIM crítico $g=1,h=0$": tfim(N, 1, 1, 0),
    "TFIM campo fuerte $g=h=3$": tfim(N, 1, 3, 3),
    "XYZ + campos": heisenberg_field(N, 1.0, 0.7, 0.4, hx=0.5, hz=0.3),
    "XXX + campo $X$": heisenberg_field(N, 1, 1, 1, hx=1.0),
}
ANS = {"su4": "SU(4)", "zxz": "ZXZ+CNOT"}
SHOTS = [100, 1_000, 10_000, 100_000]
N_REP = 200
DELTA = 0.05  # nivel de confianza total 1 - DELTA para la versión corregida


def exact_G(ops, params_list, H, basis):
    """G^ex_m[i,j] = <Psi_i| U(phi_m) e^{-iH m dt} |Psi_j> (evolución exacta)."""
    B = np.stack([np.asarray(b).reshape(-1) for b in basis], 1)
    E = sl.expm(-1j * H * DT)
    Gs, Em = [], np.eye(H.shape[0])
    for m, p in enumerate(params_list):
        if m:
            Em = E @ Em
        U = np.asarray(ops_unitary(N, ops, p))
        Gs.append(B.conj().T @ U @ Em @ B)
    return np.array(Gs)


def fids(Gs, C):
    return np.abs(np.einsum("ki,mij,kj->mk", C.conj(), Gs, C)) ** 2


def hoeffding_lower(f_est, shots, n_meas):
    """Cota inferior de confianza: con prob. >= 1 - DELTA todas las n_meas
    estimaciones cumplen f >= f_est - sqrt(ln(n_meas/DELTA) / (2 shots))."""
    return np.clip(f_est - np.sqrt(np.log(n_meas / DELTA) / (2 * shots)), 0, 1)


def main():
    rng = np.random.default_rng(SEED)
    basis = subspace_basis(N)
    states, labels = training_states(basis, ("0", "1", "+"))
    C_train = np.array([[1, 0], [0, 1], [1 / np.sqrt(2), 1 / np.sqrt(2)]], complex)
    res = {"A": {}, "B": {}, "C": {}}
    runs = {}

    # ------------------------------------------------------------------ Parte A + B
    fig, axs = plt.subplots(2, len(HAMS), figsize=(4.2 * len(HAMS), 7.5), squeeze=False)
    for c, (hname, groups) in enumerate(HAMS.items()):
        trot = trotter_step_ops(groups, DT)
        H = hamiltonian_matrix(N, groups)
        for r, (a, aname) in enumerate(ANS.items()):
            print(f"== {hname} / {aname}", flush=True)
            ops, npar, ident = ansatz(a, N)
            run = run_svqs(ops, ident, trot, states, N_STEPS, tol=1e-4, max_sweeps=60,
                           seed=SEED, verbose=False)
            an = analyze(run, ops, trot, basis, labels, seed=SEED)
            s = summary(an)
            ft, lt = an["fid_train"], an["lb_train"]
            s["gap_prop1_mean"] = float(np.mean(ft[1:] - lt[1:]))
            s["gap_prop1_final"] = float(np.mean(ft[-1] - lt[-1]))
            # Parte B: fidelidad con la evolución exacta
            Gex = exact_G(ops, run["params"], H, basis)
            f_ex = fids(Gex, C_train)
            s["exact_min_fid_final"] = float(f_ex[-1].min())
            s["exact_prop1_violations"] = int(np.sum(f_ex < lt - 1e-9))
            s["exact_max_violation"] = float(np.max(lt - f_ex))
            s["norm_H"] = float(np.linalg.norm(H, 2))
            res["A"][f"{hname} | {aname}"] = s
            runs[(hname, a)] = (run, an, f_ex)
            print("   prop1 viol:", s["prop1_violations"], "sdp viol:", s.get("sdp_violations"),
                  "| exacto viol:", s["exact_prop1_violations"],
                  "max:", round(s["exact_max_violation"], 4),
                  "| fid final:", s["fid_train_final"], flush=True)
            ax = axs[r, c]
            ax.plot(TIMES, an["fid_rand"][:, :200].min(1), "-", color="goldenrod",
                    lw=2, label="mín. estados aleatorios")
            ax.plot(TIMES, np.nanmin(an["lb_rand"], 1), "--", color="goldenrod",
                    label="mín. cota SDP")
            for i, (l, col) in enumerate(zip(labels, ["tab:blue", "tab:red", "tab:green"])):
                ax.plot(TIMES, ft[:, i], "o-", color=col, ms=3)
                ax.plot(TIMES, lt[:, i], ":", color=col)
                ax.plot(TIMES, f_ex[:, i], "x", color=col, ms=5)
            ax.set(title=f"{hname}\n{aname}", ylim=(0, 1.02), xlabel=r"Tiempo ($1/J$)")
            if c == 0:
                ax.set_ylabel("Fidelidad")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="k", marker="o", ms=3, label="fidelidad real (vs Trotter)"),
               Line2D([], [], color="k", ls=":", label="cota Prop. 1"),
               Line2D([], [], color="k", marker="x", ls="", label="fidelidad vs evolución exacta"),
               Line2D([], [], color="goldenrod", lw=2, label="mín. 500 estados aleatorios"),
               Line2D([], [], color="goldenrod", ls="--", label="mín. cota SDP (200 estados)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9,
               bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    savefig(fig, "aporte_hamiltonianos.png")

    # ------------------------------------------------------------------ Parte C
    sdp = SDPBound(2, standard_constraint_states(2))
    C_r = np.array([np.asarray(x) for x in
                    (lambda z: z / np.linalg.norm(z, axis=1, keepdims=True))(
                        rng.normal(size=(30, 2)) + 1j * rng.normal(size=(30, 2)))])
    figc, axc = plt.subplots(1, 3, figsize=(15, 4.2))
    for hname in HAMS:
        run, an, _ = runs[(hname, "su4")]
        f = run["f_exact"]  # (pasos, 3) fidelidades exactas por paso
        ft = an["fid_train"]
        fr_final = fids(an["Gs"], C_r)[-1]
        n_meas = f.size
        row = {}
        for S in SHOTS:
            v_naive = v_hoef = 0
            sdp_naive = sdp_hoef = sdp_tot = 0
            mags, gaps_h = [], []
            for rep in range(N_REP):
                fe = rng.binomial(S, np.clip(f, 0, 1)) / S
                for kind, fe_used in (("naive", fe), ("hoef", hoeffding_lower(fe, S, n_meas))):
                    lb = np.stack([prop1_bound(fe_used[:, i]) for i in range(3)], 1)
                    viol = np.any(ft[1:] < lb[1:] - 1e-12)
                    if kind == "naive":
                        v_naive += viol
                        mags.append(max(0.0, float(np.max(lb[1:] - ft[1:]))))
                    else:
                        v_hoef += viol
                        gaps_h.append(float(np.mean(ft[-1] - lb[-1])))
                    if rep < 25:  # verificación SDP en t final (más costosa)
                        L = lb[-1]
                        bad = any(sdp.solve(C_r[k], L) > fr_final[k] + 1e-7
                                  for k in range(len(C_r)))
                        if kind == "naive":
                            sdp_naive += bad
                        else:
                            sdp_hoef += bad
                sdp_tot += rep < 25
            row[S] = {"prop1_naive": v_naive / N_REP, "prop1_hoeffding": v_hoef / N_REP,
                      "sdp_naive": sdp_naive / sdp_tot, "sdp_hoeffding": sdp_hoef / sdp_tot,
                      "prop1_naive_mean_max_violation": float(np.mean(mags)),
                      "hoeffding_mean_gap_final": float(np.mean(gaps_h))}
            print(f"   {hname} S={S}: {row[S]}", flush=True)
        res["C"][hname] = row
        axc[0].semilogx(SHOTS, [row[S]["prop1_naive"] for S in SHOTS], "o-", label=hname)
        axc[1].loglog(SHOTS, [row[S]["prop1_naive_mean_max_violation"] for S in SHOTS], "o-",
                      label=hname)
        axc[2].semilogx(SHOTS, [row[S]["prop1_hoeffding"] for S in SHOTS], "o-", label=hname)
    axc[1].loglog(SHOTS, [1 / np.sqrt(S) for S in SHOTS], "k--", label=r"$1/\sqrt{S}$")
    axc[0].set(title="(a) $f$ estimadas: prob. de violación", xlabel="Disparos por circuito $S$",
               ylabel="Prob. de que la cota falle\n(algún paso $m$, algún estado)",
               ylim=(-0.03, 1.03))
    axc[1].set(title="(b) $f$ estimadas: tamaño de la violación", xlabel="Disparos por circuito $S$",
               ylabel="Violación máxima promedio")
    axc[2].set(title=f"(c) Corrección de Hoeffding ($\\delta={DELTA}$)",
               xlabel="Disparos por circuito $S$", ylim=(-0.03, 1.03),
               ylabel="Prob. de violación")
    axc[0].legend(fontsize=7)
    axc[1].legend(fontsize=7)
    figc.tight_layout()
    savefig(figc, "aporte_disparos.png")
    save_json("aporte.json", res)


if __name__ == "__main__":
    main()
