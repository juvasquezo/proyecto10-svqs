"""Construye notebooks/proyecto10.ipynb (corre todo de principio a fin con semilla fija)."""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Proyecto 10 — Simulación variacional en subespacio con cotas inferiores de fidelidad\n"
       "Replicación de Park *et al.*, arXiv:2509.06360 (\"Subspace Variational Quantum Simulation: "
       "Fidelity Lower Bounds as Measures of Training Success\").\n\n"
       "Este notebook corre **todo** desde cero con semilla fija (`SEED = 1234`). "
       "El código está en el paquete `svqs/` y en `scripts/`. Tiempo total: unos 15-25 min en CPU."),
    code("import os, sys\n"
         "ROOT = os.path.abspath('..')\n"
         "os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts'))\n"
         "from IPython.display import Image, Markdown, display\n"
         "import json"),
    md("## 1. Modelo\n"
       "Ising con campo transversal y longitudinal (Ec. 13): "
       "$H=-J\\sum_j X_jX_{j+1}-g\\sum_j Z_j-h\\sum_j X_j$, con $J=g=h=1$. "
       "Paso de Trotter de 2.º orden $T(\\delta t)$ con $\\delta t=0.1$ y $t=1$ (10 pasos).\n\n"
       "En el paso $m$ se minimiza (Ec. 3)\n"
       "$$C_m(\\phi_m)=1-\\frac{1}{2d-1}\\Big(\\sum_i|\\langle\\Psi_i(\\phi_m)|T|\\Psi_i(\\bar\\phi_{m-1})\\rangle|^2"
       "+\\sum_{i\\ge1}|\\langle\\Psi^+_i(\\phi_m)|T|\\Psi^+_i(\\bar\\phi_{m-1})\\rangle|^2\\Big)$$\n"
       "y se usan las fidelidades por paso $f_{i,j}$ para la cota de la Proposición 1 y el SDP del Teorema 1."),
    code("from svqs.models import ansatz, tfim, trotter_step_ops\n"
         "from svqs.sim import ops_unitary\n"
         "import numpy as np, jax.numpy as jnp\n"
         "for name in ['su4', 'zxz']:\n"
         "    ops, npar, ident = ansatz(name, 2)\n"
         "    U = np.asarray(ops_unitary(2, ops, jnp.array(ident)))\n"
         "    print(f'{name}: {npar} parámetros, |Tr U(φ_id)|/4 = {abs(np.trace(U))/4:.6f}  (identidad)')"),
    md("## 2. Fig. 2 — cota inferior por SDP"),
    code("import fig2_sdp; fig2_sdp.main()\ndisplay(Image('figures/fig2_sdp.png'))"),
    md("## 3. Figs. 4 y 8 — Ising de 2 qubits\n"
       "Escenarios: simulación ideal con tolerancias $10^{-3}, 10^{-4}, 10^{-6}$; 50 000 disparos; "
       "50 000 disparos + despolarizante 1 % por CNOT. Fig. 8: menos estados de entrenamiento."),
    code("import fig4_fig8_2q; fig4_fig8_2q.main()\n"
         "for f in ['fig4_2q.png', 'fig4_tolerancias.png', 'fig4_ruido.png', 'fig8_ablation.png']:\n"
         "    display(Image('figures/' + f))"),
    md("## 4. Fig. 7 — Ising de 10 qubits (SGD, lr = 0.1)"),
    code("import fig7_10q; fig7_10q.main()\ndisplay(Image('figures/fig7_10q.png'))"),
    md("## 5. Tabla de replicación"),
    code("import make_table; make_table.main()\n"
         "display(Markdown(open('results/tabla_replicacion.md').read()))"),
    md("## 6. Aporte propio — ¿sigue valiendo la cota al cambiar el Hamiltoniano?\n"
       "A) barrido de Hamiltonianos; B) comparación con la evolución exacta; "
       "C) fidelidades estimadas con disparos y corrección de Hoeffding."),
    code("import aporte; aporte.main()\n"
         "display(Image('figures/aporte_hamiltonianos.png')); display(Image('figures/aporte_disparos.png'))"),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
nbf.write(nb, os.path.join(ROOT, "notebooks", "proyecto10.ipynb"))
print("notebooks/proyecto10.ipynb")
