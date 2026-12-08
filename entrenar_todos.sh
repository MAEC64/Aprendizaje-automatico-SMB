#!/usr/bin/env bash
# Entrena los agentes A y B con varias semillas, todos en paralelo (un proceso cada uno).
# Uso:  ./entrenar_todos.sh [episodios] [semillas...]
#       ./entrenar_todos.sh 2000 0 1 2      (por defecto: 2000 episodios, semillas 0 1 2)
# Python: usa $PYTHON si está definido; si no, .venv/bin/python; si no, el python3 activo.
#       PYTHON=~/mario-ml/.venv/bin/python ./entrenar_todos.sh 2000 0 1 2
# Antes hay que correr los pasos 01 a 04 (el agente B necesita resultados/q_inicial_humana.npy).
set -e
cd "$(dirname "$0")"
EPISODIOS=${1:-2000}
shift || true
SEMILLAS=${@:-0 1 2}
if [ -z "$PYTHON" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=$(command -v python3); fi
fi
echo "Python: $PYTHON"
"$PYTHON" - <<'EOF'
import sys
sys.path.insert(0, "src")
import numpy as np, comun
ruta = comun.RESULTADOS / "q_inicial_humana.npy"
if not ruta.exists():
    sys.exit("Falta resultados/q_inicial_humana.npy: corre antes 01_cargar_dataset, 02_exploracion, "
             "03_regresion y 04_tabla_q_humana.")
if np.load(ruta).shape[0] != comun.N_ESTADOS:
    sys.exit("q_inicial_humana.npy es de una versión anterior del estado: corre de nuevo 01 y 04.")
EOF
mkdir -p resultados
for s in $SEMILLAS; do
  for ag in A B; do
    echo "Lanzando agente $ag, semilla $s ($EPISODIOS episodios)"
    nohup "$PYTHON" -u src/05_entrenar_agente.py --agente "$ag" --semilla "$s" \
      --episodios "$EPISODIOS" > "resultados/log_${ag}_s${s}.txt" 2>&1 &
  done
done
echo "Sigue el avance con:  tail -f resultados/log_A_s0.txt"
wait
echo "Terminado. Ahora corre:  $PYTHON src/06_evaluar.py  y luego 07_grabar_video.py y 08_resumen_reporte.py"
