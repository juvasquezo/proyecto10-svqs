"""Dibuja los ansatz del proyecto (sigue exactamente svqs/models.py).

Salidas (en figures/):
  circuito_su4.png      bloque SU(4) de 2 qubits (15 parámetros, 3 CNOT)
  circuito_zxz.png      ansatz ZXZ+CNOT (12 parámetros, 2 CNOT)
  circuito_escalera.png escalera de bloques SU(4) en 10 qubits, 2 capas
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
INK, TEAL, AMBER, GREY = "#1B1F3B", "#0E9F9A", "#E0A100", "#D9DDE6"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})


def wires(ax, n, x0, x1, labels):
    for q in range(n):
        ax.plot([x0, x1], [-q, -q], color=INK, lw=1.4, zorder=0)
        ax.text(x0 - 0.15, -q, labels[q], ha="right", va="center", fontsize=15, color=INK)


def gate(ax, x, q, label, param=True, w=0.78, h=0.62):
    ax.add_patch(FancyBboxPatch((x - w / 2, -q - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=TEAL if param else GREY, ec=INK, lw=1.2, zorder=2))
    ax.text(x, -q, label, ha="center", va="center", fontsize=14,
            color="white" if param else INK, zorder=3, fontweight="bold")


def cnot(ax, x, c, t):
    ax.plot([x, x], [-c, -t], color=INK, lw=1.6, zorder=1)
    ax.add_patch(Circle((x, -c), 0.09, color=INK, zorder=3))
    ax.add_patch(Circle((x, -t), 0.22, fc="white", ec=INK, lw=1.6, zorder=3))
    ax.plot([x - 0.22, x + 0.22], [-t, -t], color=INK, lw=1.6, zorder=4)
    ax.plot([x, x], [-t - 0.22, -t + 0.22], color=INK, lw=1.6, zorder=4)


def finish(ax, fig, name, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(os.path.join(FIG, name), dpi=220, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(name)


# ---------------------------------------------------------------- bloque SU(4)
fig, ax = plt.subplots(figsize=(9.5, 2.2))
wires(ax, 2, -0.6, 9.6, [r"$q_0$", r"$q_1$"])
x = 0
gate(ax, x, 0, r"$U_3$"); gate(ax, x, 1, r"$U_3$"); x += 1.1
cnot(ax, x, 0, 1); x += 1.0
gate(ax, x, 0, r"$R_x$"); gate(ax, x, 1, r"$R_z$"); x += 1.0
gate(ax, x, 0, "H", param=False); x += 0.9
cnot(ax, x, 0, 1); x += 0.9
gate(ax, x, 0, "H", param=False); x += 1.0
gate(ax, x, 1, r"$R_z$"); x += 1.0
cnot(ax, x, 0, 1); x += 1.1
gate(ax, x, 0, r"$U_3$"); gate(ax, x, 1, r"$U_3$")
finish(ax, fig, "circuito_su4.png", (-1.2, 9.7), (-1.5, 0.5))

# ---------------------------------------------------------------- ZXZ + CNOT
fig, ax = plt.subplots(figsize=(9.5, 2.2))
wires(ax, 2, -0.6, 9.4, [r"$q_0$", r"$q_1$"])
x = 0
for capa in range(2):
    for lab in (r"$R_z$", r"$R_x$", r"$R_z$"):
        gate(ax, x, 0, lab); gate(ax, x, 1, lab); x += 0.95
    cnot(ax, x, 0, 1); x += 1.05
finish(ax, fig, "circuito_zxz.png", (-1.2, 9.5), (-1.5, 0.5))

# ---------------------------------------------------------------- escalera 10q
n = 10
fig, ax = plt.subplots(figsize=(13, 4.2))
wires(ax, n, -0.5, 2 * (n - 1) * 0.75 + 0.2, [rf"$q_{{{q + 1}}}$" for q in range(n)])
for capa, col in enumerate((TEAL, AMBER)):
    for j in range(n - 1):
        xc = (capa * (n - 1) + j) * 0.75 + 0.3
        ax.add_patch(FancyBboxPatch((xc - 0.3, -j - 1 - 0.32), 0.6, 1.64,
                                    boxstyle="round,pad=0.0,rounding_size=0.1",
                                    fc=col, ec=INK, lw=1.1, zorder=2))
    x_mid = (capa * (n - 1) + (n - 2) / 2) * 0.75 + 0.3
    ax.text(x_mid, 0.75, f"capa {capa + 1}", ha="center", va="bottom", fontsize=15,
            color=col, fontweight="bold")
finish(ax, fig, "circuito_escalera.png", (-1.1, 2 * (n - 1) * 0.75 + 0.3), (-n + 0.5, 1.3))
