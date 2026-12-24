"""Replica la Fig. 2: cota inferior de fidelidad por SDP para un subespacio de dimensión 2."""
import numpy as np
from common import plt, savefig, save_json

from svqs.bounds import SDPBound, standard_constraint_states

PHIS = [(0, r"$\phi=0$"), (np.pi / 4, r"$\phi=\pi/4$"), (np.pi / 2, r"$\phi=\pi/2$"),
        (np.pi, r"$\phi=\pi$")]
STYLES = ["-", ":", "--", "-."]


def state(theta, phi):
    return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])


def main():
    sdp_min = SDPBound(2, standard_constraint_states(2))
    sdp_ext = SDPBound(2, standard_constraint_states(2, with_minus=True))
    thetas = np.linspace(0, np.pi, 41)
    eps = np.linspace(0, 0.1, 21)
    out = {"theta_over_pi": (thetas / np.pi).tolist(), "eps": eps.tolist()}
    fig, axs = plt.subplots(2, 2, figsize=(9, 7))
    for k, (sdp, nc) in enumerate([(sdp_min, 3), (sdp_ext, 4)]):
        for (phi, lab), ls in zip(PHIS, STYLES):
            lb_t = [sdp.solve(state(t, phi), [0.99] * nc) for t in thetas]
            lb_e = [sdp.solve(state(np.pi / 2, phi), [1 - e] * nc) for e in eps]
            out[f"{'ab'[k]}_{lab}"] = lb_t
            out[f"{'cd'[k]}_{lab}"] = lb_e
            axs[0, k].plot(thetas / np.pi, lb_t, ls, label=lab)
            axs[1, k].plot(eps, lb_e, ls, label=lab)
    for k in range(2):
        axs[0, k].set(xlabel=r"$\theta/\pi$", ylabel="Cota inferior de fidelidad",
                      ylim=(0.6, 1.01))
        axs[1, k].set(xlabel=r"$\epsilon$", ylabel="Cota inferior de fidelidad",
                      ylim=(0, 1.01))
    for ax, t in zip(axs.flat, ["(a) $F_0=F_1=F_1^+=0.99$",
                                "(b) además $F_1^-=0.99$",
                                r"(c) $F=1-\epsilon$, estado con $\theta=\pi/2$",
                                r"(d) además $F_1^-=1-\epsilon$"]):
        ax.set_title(t, fontsize=10)
    axs[0, 0].legend(fontsize=9)
    fig.tight_layout()
    savefig(fig, "fig2_sdp.png")
    # valores clave para la tabla de replicación
    lab = r"$\phi=\pi$"
    key = {"a_min_phi_pi": min(out["a_" + lab]), "b_min_phi_pi": min(out["b_" + lab]),
           "c_phi_pi_eps0.1": out["c_" + lab][-1], "d_phi_pi_eps0.1": out["d_" + lab][-1]}
    out["key_values"] = key
    save_json("fig2_sdp.json", out)
    print(key)


if __name__ == "__main__":
    main()
