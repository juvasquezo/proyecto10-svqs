#!/usr/bin/env bash
# Reproduce todos los resultados desde cero (semilla fija = 1234).
# Uso: bash run_all.sh        (≈ 15-25 min en un portátil, solo CPU)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
mkdir -p results figures
echo "[1/4] Fig. 2 (cotas SDP)";               $PY scripts/fig2_sdp.py     | tee results/log_fig2.txt
echo "[2/4] Figs. 4 y 8 (2 qubits)";           $PY scripts/fig4_fig8_2q.py | tee results/log_fig4_fig8.txt
echo "[3/4] Fig. 7 (10 qubits)";               $PY scripts/fig7_10q.py     | tee results/log_fig7.txt
echo "[4/4] Aporte (Hamiltonianos y disparos)"; $PY scripts/aporte.py       | tee results/log_aporte.txt
$PY scripts/make_table.py
$PY scripts/fig_circuitos.py
echo "Listo: figuras en figures/, números en results/*.json y results/tabla_replicacion.md"
