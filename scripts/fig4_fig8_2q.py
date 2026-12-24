"""Replica las Figs. 4 y 8: Ising de 2 qubits (J = g = h = 1), subespacio {|00>, |11>},
t = 1, dt = 0.1 (10 pasos), Trotter de 2.º orden, optimizador secuencial (NFT).

Escenarios de la Fig. 4 (el paper usó el procesador ibm_yonsei, tolerancia 1e-3):
  ideal_1e-3 / 1e-4 / 1e-6 : fidelidades exactas (vector de estado) con distintas
                             tolerancias de parada del optimizador
  shots_1e-3               : 50 000 disparos por circuito, como en el experimento
  ruido_1e-3               : 50 000 disparos + despolarizante de 2 qubits p = 1 % por CNOT
Fig. 8: entrenamiento con menos estados ({00,11}, {00}, {11}), tolerancia 1e-4 y
50 000 disparos (como la simulación del notebook de los autores).
"""
import os

import numpy as np
from common import COLORS, LABELS_2Q, RES, SEED, plt, save_json, savefig

from svqs.analysis import analyze, summary
from svqs.models import ansatz, subspace_basis, tfim, training_states, trotter_step_ops
from svqs.training import run_svqs

N, T_TOTAL, N_STEPS = 2, 1.0, 10
DT = T_TOTAL / N_STEPS
TIMES = np.linspace(0, T_TOTAL, N_STEPS + 1)
ANSATZ = {"su4": "SU(4)", "zxz": "ZXZ+CNOT"}
SCEN = {
    "ideal_1e-3": dict(shots=None, p2q=0.0, tol=1e-3, max_sweeps=40),
    "ideal_1e-4": dict(shots=None, p2q=0.0, tol=1e-4, max_sweeps=40),
    "ideal_1e-6": dict(shots=None, p2q=0.0, tol=1e-6, max_sweeps=200),
    "shots_1e-3": dict(shots=50_000, p2q=0.0, tol=1e-3, max_sweeps=40),
    "ruido_1e-3": dict(shots=50_000, p2q=0.01, tol=1e-3, max_sweeps=40),
}
TITLES = {"ideal_1e-3": "ideal, tol $10^{-3}$", "ideal_1e-4": "ideal, tol $10^{-4}$",
          "ideal_1e-6": "ideal, tol $10^{-6}$",
          "shots_1e-3": "50k disparos, tol $10^{-3}$",
          "ruido_1e-3": "50k disparos + ruido 1 %, tol $10^{-3}$"}


def plot_panel(ax, an, title, ylim=(0.6, 1.005)):
    for k in range(an["fid_rand"].shape[1]):
        ax.plot(TIMES, an["fid_rand"][:, k], color="gold", alpha=0.06, lw=1)
    for i, l in enumerate(an["labels"]):
        ax.plot(TIMES, an["fid_train"][:, i], "o-", color=COLORS[l], ms=4,
                label=LABELS_2Q[l])
        if not np.all(np.isnan(an["lb_train"][:, i])):
            ax.plot(TIMES, an["lb_train"][:, i], ".:", color=COLORS[l],
                    label="cota " + LABELS_2Q[l])
    ax.set(title=title, ylim=ylim, xlabel=r"Tiempo (unidades de $1/J$)", ylabel="Fidelidad")


def main():
    trot = trotter_step_ops(tfim(N), DT)
    basis = subspace_basis(N)
    results, analyses = {}, {}
    # ------------------------------------------------------------------ Fig. 4
    for sc, kw in SCEN.items():
        for a, aname in ANSATZ.items():
            print(f"== Fig4 {aname} / {sc}", flush=True)
            ops, npar, ident = ansatz(a, N)
            states, labels = training_states(basis, ("0", "1", "+"))
            run = run_svqs(ops, ident, trot, states, N_STEPS, seed=SEED, verbose=False, **kw)
            an = analyze(run, ops, trot, basis, labels, seed=SEED)
            s = summary(an)
            s["iters"] = run["iters"].tolist()
            if kw["shots"]:  # cota calculada con las fidelidades *medidas*
                an_est = analyze(run, ops, trot, basis, labels, seed=SEED,
                                 use_estimated=True)
                s["con_fidelidades_estimadas"] = summary(an_est)
            results[f"{a}_{sc}"] = s
            analyses[(a, sc)] = an
            print("  ", {k: v for k, v in s.items() if k != "con_fidelidades_estimadas"},
                  flush=True)
            np.savez(os.path.join(RES, f"run2q_{a}_{sc}.npz"),
                     params=np.array(run["params"]), f_exact=run["f_exact"],
                     fid_train=an["fid_train"], lb_train=an["lb_train"],
                     fid_rand=an["fid_rand"], lb_rand=an.get("lb_rand", np.zeros(0)))

    def grid(scens, name):
        fig, axs = plt.subplots(len(scens), 2, figsize=(10, 3.6 * len(scens)), squeeze=False)
        for r, sc in enumerate(scens):
            for c, (a, aname) in enumerate(ANSATZ.items()):
                plot_panel(axs[r, c], analyses[(a, sc)], f"{aname} — {TITLES[sc]}")
        axs[0, 0].legend(fontsize=8, ncol=2, loc="lower left")
        fig.tight_layout()
        savefig(fig, name)

    grid(["ideal_1e-4", "ruido_1e-3"], "fig4_2q.png")
    grid(["ideal_1e-3", "ideal_1e-4", "ideal_1e-6"], "fig4_tolerancias.png")
    grid(["shots_1e-3", "ruido_1e-3"], "fig4_ruido.png")

    # ------------------------------------------------------------------ Fig. 8
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    ev_labels = ["0", "1", "+1"]
    for r, (a, aname) in enumerate(ANSATZ.items()):
        ops, npar, ident = ansatz(a, N)
        for c, which in enumerate([("0", "1"), ("0",), ("1",)]):
            print(f"== Fig8 {aname} entrenado con {which}", flush=True)
            tr_states, tr_labels = training_states(basis, which)
            # como en la simulación de los autores (AerSimulator, 50 000 disparos)
            run = run_svqs(ops, ident, trot, tr_states, N_STEPS, tol=1e-4,
                           max_sweeps=40, seed=SEED, verbose=False, shots=50_000)
            an = analyze(run, ops, trot, basis, ev_labels, n_sdp=0, seed=SEED,
                         train_labels=tr_labels)
            key = f"fig8_{a}_{'_'.join(which)}"
            results[key] = {
                "fid_final": dict(zip(ev_labels, an["fid_train"][-1].round(4).tolist())),
                "min_fid_rand_final": float(an["fid_rand"][-1].min())}
            print("  ", results[key], flush=True)
            plot_panel(axs[r, c], an, f"{aname}: entrenado con "
                       + ", ".join(LABELS_2Q[w] for w in which), ylim=(0, 1.02))
    axs[0, 0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    savefig(fig, "fig8_ablation.png")
    save_json("fig4_fig8_2q.json", results)


if __name__ == "__main__":
    main()
