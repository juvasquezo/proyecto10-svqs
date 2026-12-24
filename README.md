# Proyecto 10 — Simulación variacional en subespacio con cotas inferiores de fidelidad

Replicación en simulador de **Park, Lee, Bang, Ryu y Baek**, *Subspace Variational Quantum Simulation:
Fidelity Lower Bounds as Measures of Training Success*, [arXiv:2509.06360](https://arxiv.org/abs/2509.06360),
más un aporte propio: **¿sigue siendo válida la cota al cambiar el Hamiltoniano?**

## Cómo correrlo (desde cero)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh            # ≈ 20-30 min en CPU; semilla fija 1234
```

También puedes abrir `notebooks/proyecto10.ipynb`, que ejecuta lo mismo paso a paso y muestra las figuras.
Cada script se puede correr por separado (`python scripts/fig2_sdp.py`, etc.).

## Qué hay en el repositorio

| Ruta | Contenido |
|---|---|
| `svqs/sim.py` | Simulador de vector de estado en JAX (compuertas, circuitos, canal despolarizante para 2 qubits) |
| `svqs/models.py` | Hamiltonianos (Ising, Heisenberg XYZ), paso de Trotter de 2.º orden, ansatz SU(4), ZXZ+CNOT y escalera de SU(4) |
| `svqs/training.py` | Algoritmo iterativo (costo de la Ec. 3), optimizador secuencial NFT y SGD (Optax) |
| `svqs/bounds.py` | Cota de la Proposición 1 y SDP del Teorema 1 (CVXPY + Clarabel) |
| `svqs/analysis.py` | Fidelidades reales, estados aleatorios (Haar) y verificación de las cotas |
| `scripts/fig2_sdp.py` | Fig. 2 del paper |
| `scripts/fig4_fig8_2q.py` | Figs. 4 y 8 (Ising de 2 qubits; 5 escenarios y ablación) |
| `scripts/fig7_10q.py` | Fig. 7 (Ising de 10 qubits, 1 y 2 capas) |
| `scripts/aporte.py` | Aporte: barrido de Hamiltonianos, comparación con la evolución exacta y efecto de los disparos |
| `scripts/make_table.py` | Tabla de replicación → `results/tabla_replicacion.md` |
| `scripts/fig_circuitos.py` | Diagramas de los ansatz (presentación) |
| `figures/`, `results/` | Figuras y números (JSON) generados |
| `informe/informe.typ` → `informe.pdf` | Informe final (Typst) |
| `presentacion/presentacion.pptx` | Presentación de 10 min |

## Parámetros (tomados del paper y del código de los autores)

- $H = -J\sum X_jX_{j+1} - g\sum Z_j - h\sum X_j$, con $J=g=h=1$, $t=1$, $\delta t=0.1$ (10 pasos), Trotter de 2.º orden.
- 2 qubits: subespacio $\{|00\rangle,|11\rangle\}$, estados de entrenamiento $|00\rangle,|11\rangle,|+\rangle$; ansatz SU(4) y ZXZ+CNOT; optimización secuencial (NFT).
- 10 qubits: escalera de bloques SU(4), 1 y 2 capas; SGD con lr = 0.1 (hasta 20 000 iteraciones por paso temporal, dato que el paper no reporta).
- Verificación: 500 estados aleatorios (Haar) del subespacio; cota SDP para 200 de ellos en cada paso.

## Resultados principales

Ver `results/tabla_replicacion.md`. En resumen:

- **Fig. 2**: coincide con el paper en tres cifras (mínimos 0.844 / 0.729 / 0.632).
- **Fig. 4**: con la tolerancia del paper (10⁻³) se obtiene menos fidelidad que en hardware; con 10⁻⁴ o 10⁻⁶ se supera (SU(4): 0.881 → 0.955 → 0.9999).
- **Fig. 8**: sin $|+\rangle$ la fase relativa se pierde ($F(|+\rangle)=0.11$), pero solo cuando hay ruido de disparos.
- **Fig. 7**: 10 qubits, 0.759 (1 capa; paper ≈ 0.78) y 0.989 (2 capas; paper > 0.99).
- **Cotas**: 0 violaciones en 49 126 verificaciones.
- **Aporte**: la cota vale para los 5 Hamiltonianos probados, pero (B) respecto a la evolución de Trotter, no a la exacta, y (C) solo con fidelidades exactas. Con fidelidades estimadas con disparos falla; una corrección de Hoeffding la restituye.

## Herramientas

JAX, Optax, CVXPY/Clarabel, NumPy, Matplotlib; informe en Typst y presentación con python-pptx.
