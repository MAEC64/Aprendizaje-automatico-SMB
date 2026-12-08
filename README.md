# mario-ml

Proyecto: una IA aprende a jugar el nivel 1-1 de Super Mario Bros con
Q-learning, usando partidas humanas (dataset de Rafael C. Pinto) para una curva de
referencia (regresión lineal, polinomial y por nudos) y para inicializar la tabla Q.

Probado en Python 3.14 (Ubuntu 26.04 LTS).

Inicio rápido:

    sudo apt install -y python3-venv python3-dev build-essential git git-lfs 7zip
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python src/00_probar_entorno.py

Datos: descomprimir en `datos/` los niveles del mundo 1 de `data-smb.7z`
(el 1-1 para todo y el 1-2, 1-3 y 1-4 para los consejos del agente B):

    7z x data-smb.7z -odatos/smb '*_1-1_*' '*_1-2_*' '*_1-3_*' '*_1-4_*' -r

Orden:

    python src/01_cargar_dataset.py
    python src/02_exploracion.py
    python src/03_regresion.py            # con --prueba UNA sola vez, para el reporte final
    python src/04_tabla_q_humana.py --bono 10
    ./entrenar_todos.sh 2000 0 1 2        # o 05_entrenar_agente.py por agente y semilla
    python src/06_evaluar.py
    python src/07_grabar_video.py --agente B --semilla 0   # mejor tabla; --tabla final para la última
    python src/08_resumen_reporte.py      # cifras para el reporte en resultados/reporte_cifras.md

Si el entorno virtual no está en `.venv/`, se indica con `PYTHON=` (por ejemplo
`PYTHON=~/mario-ml/.venv/bin/python ./entrenar_todos.sh 2000 0 1 2`).

Cambios del avance 3 (siguientes pasos del segundo reporte):

1. Se guarda la mejor tabla Q de las evaluaciones (`_q_mejor.npy`) y al final del
   entrenamiento bajan poco a poco la tasa de aprendizaje y la exploración. La
   tabla final y la mejor se comparan con una evaluación final nueva de 31 partidas.
2. Consejos del agente B con los niveles 1-1 a 1-4 (que sí tienen huecos); en cada
   situación manda el 1-1 si tiene datos suficientes. Un hueco ahora es "no hay
   suelo debajo de los pies de Mario" (antes: la fila inferior de la pantalla),
   para que las plataformas del 1-3 no cuenten como hueco.
3. El estado distingue obstáculo bajo (1-2 bloques) y alto (3 o más): 120 estados.
4. Se quitan la animación del final del nivel y los momentos sin control de la
   exploración y de los consejos (la regresión quita la animación final).
5. La regresión prueba hasta 25 nudos y grado 12, y avisa si el elegido queda en el borde.
6. Comparación con la persona por el segundo en que llega a 500, 1 000 y 1 500 px.
7. `03_regresion.py --prueba` evalúa una sola vez la partida reservada.
