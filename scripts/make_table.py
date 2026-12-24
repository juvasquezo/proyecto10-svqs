"""Genera results/tabla_replicacion.md (valor reportado vs. valor obtenido)."""
import json
import os

from common import RES


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, n=3):
    return "—" if x is None else f"{x:.{n}f}"


def main():
    rows = []
    f2 = load("fig2_sdp.json")
    if f2:
        def v(panel, phi, idx):
            return f2[f"{panel}_$\\phi={phi}$"][idx]
        rows += [
            ("Fig. 2(a)", r"mín. cota, φ=π/4", "≈ 0.85", f(min(f2["a_$\\phi=\\pi/4$"]))),
            ("Fig. 2(a)", r"mín. cota, φ=π/2", "≈ 0.73", f(min(f2["a_$\\phi=\\pi/2$"]))),
            ("Fig. 2(a)", r"mín. cota, φ=π", "≈ 0.63", f(min(f2["a_$\\phi=\\pi$"]))),
            ("Fig. 2(b)", r"mín. cota, φ=π/2 (con F₁⁻)", "≈ 0.80", f(min(f2["b_$\\phi=\\pi/2$"]))),
            ("Fig. 2(c)", r"cota en ε=0.1, φ=π/4", "≈ 0.50", f(v("c", "\\pi/4", -1))),
            ("Fig. 2(c)", r"cota en ε=0.1, φ=π", "≈ 0.10", f(v("c", "\\pi", -1))),
            ("Fig. 2(d)", r"cota en ε=0.1, φ=π/2 (con F₁⁻)", "≈ 0.40", f(v("d", "\\pi/2", -1))),
        ]
    f4 = load("fig4_fig8_2q.json")
    if f4:
        for a, an, rep in (("su4", "SU(4)", "> 0.94"), ("zxz", "ZXZ+CNOT", "> 0.86")):
            for sc, lab in (("ideal_1e-3", "ideal, tol 1e-3"), ("ideal_1e-4", "ideal, tol 1e-4"),
                            ("ideal_1e-6", "ideal, tol 1e-6"),
                            ("ruido_1e-3", "50k disparos + ruido 1 %, tol 1e-3")):
                s = f4[f"{a}_{sc}"]
                rows.append(("Fig. 4", f"{an}: mín. fidelidad de los 3 estados ({lab})",
                             rep + " (hardware)", f(s["min_fid_train_all_t"])))
            s = f4[f"{a}_ideal_1e-4"]
            rows.append(("Fig. 4", f"{an}: mín. fidelidad 500 estados aleatorios en t=1 (tol 1e-4)",
                         "comparable a los 3 estados", f(s["min_fid_rand_final"])))
            rows.append(("Fig. 4", f"{an}: violaciones de Prop. 1 / SDP (todos los escenarios)",
                         "0 (teorema)",
                         " / ".join(str(sum(f4[f"{a}_{sc}"][k] for sc in
                                            ("ideal_1e-3", "ideal_1e-4", "ideal_1e-6",
                                             "shots_1e-3", "ruido_1e-3")))
                                    for k in ("prop1_violations", "sdp_violations"))))
        for a, an, rep in (("su4", "SU(4)", "≈ 0.25"), ("zxz", "ZXZ+CNOT", "≈ 0.4")):
            s = f4[f"fig8_{a}_0_1"]
            rows.append(("Fig. 8", f"{an} entrenado solo con {{|00⟩,|11⟩}}: F(|+⟩) en t=1",
                         rep + " (leído de la figura)", f(s["fid_final"]["+1"])))
    f7 = load("fig7_10q.json")
    if f7:
        for L, rep in ((1, "≈ 0.78 (cae notablemente)"), (2, "> 0.99 (error < 1 %)")):
            s = f7.get(f"layers_{L}")
            if s:
                rows.append(("Fig. 7", f"10 qubits, {L} capa(s): mín. fidelidad 3 estados en t=1",
                             rep, f(min(s["fid_train_final"].values()), 4)))
                rows.append(("Fig. 7", f"10 qubits, {L} capa(s): mín. 500 estados aleatorios en t=1",
                             "similar a los 3 estados", f(s["min_fid_rand_final"], 4)))
                rows.append(("Fig. 7", f"10 qubits, {L} capa(s): violaciones Prop. 1 / SDP",
                             "0 (teorema)", f"{s['prop1_violations']} / {s['sdp_violations']}"))
    lines = ["| Figura | Cantidad | Reportado (paper) | Obtenido (este trabajo) |",
             "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    out = "\n".join(lines) + "\n"
    open(os.path.join(RES, "tabla_replicacion.md"), "w").write(out)
    print(out)


if __name__ == "__main__":
    main()
