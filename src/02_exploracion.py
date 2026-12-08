"""Paso 2: análisis exploratorio de las partidas humanas del nivel 1-1.

Se quita la animación del final del nivel (bandera y castillo), en la que la
persona ya no controla a Mario. Las acciones y la velocidad se analizan solo
en los fotogramas con control (sin animación final, tuberías, la pausa de
cuando Mario crece ni la espera antes de la primera pulsación).

Uso:
    python src/02_exploracion.py
Resultados (en resultados/):
    eda_curvas_avance.png, eda_velocidad.png, eda_acciones.png,
    eda_acciones_por_estado.csv, eda_consejos_por_nivel.csv
"""
import matplotlib

matplotlib.use("Agg")  # guarda imágenes sin abrir ventanas
import matplotlib.pyplot as plt
import pandas as pd

import comun

todo = comun.leer_fotogramas()            # nivel 1-1, todos los fotogramas
df = todo[~todo.tras_final]                # sin la animación del final del nivel
ctrl = todo[todo.con_control]              # solo cuando la persona controla a Mario
R = comun.RESULTADOS
nada_antes = (todo.accion_agente == 0).mean()
print(f"Fotogramas del nivel {comun.NIVEL}: {len(todo):,}. Animación final quitada: "
      f"{int(todo.tras_final.sum()):,} ({todo.tras_final.mean():.1%}). "
      f"Con control: {len(ctrl):,} ({len(ctrl) / len(todo):.1%}).")

# 1) Estadísticas descriptivas por episodio (duración = hasta tocar la bandera)
ep = df.groupby("episodio").agg(resultado=("resultado", "first"), duracion_s=("t", "max"),
                                x_max=("x", "max"))
ep["velocidad_media_px_s"] = ep.x_max / ep.duracion_s
print("Resumen por episodio:\n", ep.round(1).to_string())
print("\nEstadísticas descriptivas (hasta la bandera; velocidad solo con control):\n",
      df[["t", "x"]].describe().round(1).to_string(), "\n",
      ctrl[["velocidad"]].describe().round(1).to_string())

# 2) Curvas de avance: posición x contra tiempo (lo que modelará la regresión)
fig, ax = plt.subplots(figsize=(9, 5))
for nombre, g in df.groupby("episodio"):
    gana = g.resultado.iloc[0] == "win"
    ax.plot(g.t, g.x, color="tab:green" if gana else "tab:red", alpha=0.5, lw=1)
ax.set(xlabel="Tiempo (s)", ylabel="Posición x (px)",
       title="Avance humano en el nivel 1-1 hasta la bandera (verde = completado, rojo = fallido)")
fig.savefig(R / "eda_curvas_avance.png", dpi=120, bbox_inches="tight")

# 3) Histograma de velocidades (solo con control)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(ctrl.velocidad, bins=40, color="tab:blue")
ax.set(xlabel="Velocidad horizontal (RAM 0x0057)", ylabel="Fotogramas",
       title="Velocidad de Mario (fotogramas con control)")
fig.savefig(R / "eda_velocidad.png", dpi=120, bbox_inches="tight")

# 4) Frecuencia de acciones (traducidas a las 5 del agente; -1 = descartada)
nombres = {-1: "descartada", **dict(enumerate(comun.ACCIONES))}
conteo = ctrl.accion_agente.map(nombres).value_counts()
fig, ax = plt.subplots(figsize=(8, 4))
conteo.plot.bar(ax=ax, color="tab:orange")
ax.set(ylabel="Fotogramas", title="Acciones del jugador humano (fotogramas con control)")
fig.savefig(R / "eda_acciones.png", dpi=120, bbox_inches="tight")
print("\nAcciones del humano (fotogramas con control):\n", (conteo / len(ctrl)).round(3).to_string())
print(f"'nada' pasa de {nada_antes:.1%} (todos los fotogramas) a "
      f"{(ctrl.accion_agente == 0).mean():.1%} (solo con control)")

# 5) Qué hace el humano en cada estado del 1-1 (con control)
validas = ctrl[ctrl.accion_agente >= 0]
tabla = pd.crosstab(validas.estado, validas.accion_agente.map(nombres), normalize="index").round(2)
tabla.insert(0, "fotogramas", validas.estado.value_counts().sort_index())
tabla.insert(0, "descripcion", [comun.describir_estado(s) for s in tabla.index])
tabla.sort_values("fotogramas", ascending=False).to_csv(R / "eda_acciones_por_estado.csv")
print(f"\nEstados distintos visitados por el humano: {len(tabla)} de {comun.N_ESTADOS}")
print("Los 8 más frecuentes:\n",
      tabla.sort_values("fotogramas", ascending=False).head(8).to_string())

# 6) Datos para los consejos del agente B: qué hay delante de Mario en cada nivel del mundo 1.
#    El 1-1 casi no tiene huecos (la persona toma el atajo); los otros niveles sí.
mundo = comun.leer_fotogramas(comun.NIVELES_CONSEJOS, solo_con_control=True)
mundo = mundo[mundo.accion_agente >= 0]
terreno = mundo.estado.map(lambda s: comun.NOMBRES_TERRENO[comun.partes_estado(s)[2]])
por_nivel = pd.crosstab(mundo.nivel, terreno)[comun.NOMBRES_TERRENO]
por_nivel.insert(0, "episodios", mundo.groupby("nivel").episodio.nunique())
por_nivel.to_csv(R / "eda_consejos_por_nivel.csv")
print("\nFotogramas con control por nivel y qué hay delante de Mario:\n", por_nivel.to_string())
print(f"Estados visitados con los {len(comun.NIVELES_CONSEJOS)} niveles: {mundo.estado.nunique()} "
      f"de {comun.N_ESTADOS} (solo {comun.NIVEL}: {validas.estado.nunique()})")
print(f"\nGráficos guardados en {R}")
