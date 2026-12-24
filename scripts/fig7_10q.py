"""Replica la Fig. 7: Ising de 10 qubits (J = g = h = 1), subespacio {|0..0>, |1..1>},
ansatz de bloques SU(4) en escalera (1 y 2 capas), SGD de Optax con lr = 0.1.
El paper no reporta el número de pasos de SGD; aquí se usa un máximo fijo (MAX_STEPS)
y una tolerancia en el cambio del costo."""
import os
import sys

import numpy as np
from common import RES, SEED, plt, save_json, savefig

from svqs.analysis import analyze, summary
from svqs.models import ansatz, subspace_basis, tfim, training_states, trotter_step_ops
from svqs.training import run_svqs

N, T_TOTAL, N_STEPS = 10, 1.0, 10
DT = T_TOTAL / N_STEPS
TIMES = np.linspace(0, T_TOTAL, N_STEPS + 1)
MAX_STEPS = int(os.environ.get("SGD_MAX_STEPS", 20000))
COL = {"0": "tab:blue", "1": "tab:red", "+1": "tab:green"}
LAB = {"0": r"$|0\cdots0\rangle$", "1": r"$|1\cdots1\rangle$",
       "+1": r"$(|0\cdots0\rangle+|1\cdots1\rangle)/\sqrt{2}$"}


def main(layers_list=(1, 2)):
    trot = trotter_step_ops(tfim(N), DT)
    basis = subspace_basis(N)
    states, labels = training_states(basis, ("0", "1", "+"))
    results = {}
    fig, axs = plt.subplots(1, len(layers_list), figsize=(5.5 * len(layers_list), 4),
                            squeeze=False)
    for c, L in enumerate(layers_list):
        ops, npar, ident = ansatz("seq_su4", N, layers=L)
        print(f"== 10 qubits, {L} capa(s), {npar} parámetros", flush=True)
        run = run_svqs(ops, ident, trot, states, N_STEPS, optimizer="sgd", seed=SEED,
                       lr=0.1, max_steps=MAX_STEPS, tol=1e-10)
        an = analyze(run, ops, trot, basis, labels, seed=SEED)
        s = summary(an)
        s["sgd_steps"] = run["iters"].tolist()
        s["n_params"] = npar
        results[f"layers_{L}"] = s
        print("  ", s, flush=True)
        np.savez(os.path.join(RES, f"run10q_L{L}.npz"), params=np.array(run["params"]),
                 f_exact=run["f_exact"], fid_train=an["fid_train"],
                 lb_train=an["lb_train"], fid_rand=an["fid_rand"], lb_rand=an["lb_rand"])
        ax = axs[0, c]
        for k in range(an["fid_rand"].shape[1]):
            ax.plot(TIMES, an["fid_rand"][:, k], color="gold", alpha=0.06)
        for i, l in enumerate(labels):
            ax.plot(TIMES, an["fid_train"][:, i], "o-", color=COL[l], ms=4, label=LAB[l])
            ax.plot(TIMES, an["lb_train"][:, i], ".:", color=COL[l], label="cota " + LAB[l])
        lo = min(an["lb_train"].min(), an["fid_rand"].min())
        ax.set(title=f"({'ab'[c]}) {L} capa(s) de SU(4) — {npar} parámetros",
               xlabel=r"Tiempo ($1/J$)", ylabel="Fidelidad",
               ylim=(max(0, lo - 0.01), 1.001))
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "fig7_10q.png")
    save_json("fig7_10q.json", results)


if __name__ == "__main__":
    main(tuple(int(x) for x in sys.argv[1:]) or (1, 2))
