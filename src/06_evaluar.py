"""Paso 6: compara los agentes A y B entre sí y contra la persona.

Para cada entrenamiento se comparan dos tablas Q (ver 05_entrenar_agente.py):
    final -> la tabla al terminar el entrenamiento
    mejor -> la tabla guardada en la mejor evaluación periódica
Ambas se miden con la evaluación final (31 partidas, mismas esperas iniciales).

Comparación con la persona por hitos: en qué segundo llega cada uno a 500, 1 000
y 1 500 px (comun.HITOS). Así se compara todo el recorrido y no solo los segundos
en que el agente sigue vivo. La persona se mide en sus 5 partidas (hasta la
bandera) y con la curva de la regresión. Ojo: la persona pasa de x = 918 a
x = 2 616 por el atajo, así que llega a 1 000 y 1 500 px al salir de él.

Uso (después de entrenar al menos una semilla de cada agente):
    python src/06_evaluar.py
Resultados (en resultados/):
    curvas_aprendizaje.png, agentes_vs_humano.png, hitos_vs_humano.png,
    comparacion_agentes.csv, hitos.csv, hitos_resumen.csv
"""
import json
import re

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import comun

R = comun.RESULTADOS
COLOR = {"A": "#2a78d6", "B": "#eb6834"}          # misma identidad en todas las figuras
TINTA, TINTA_SUAVE, REJILLA = "#0b0b0b", "#52514e", "#e4e3df"
NOMBRE = {"A": "A (desde cero)", "B": "B (consejos humanos)"}


def partes(ruta):
    agente, semilla = re.match(r"agente_(\w)_s(\d+)_", ruta.name).groups()
    return agente, int(semilla)


def estilo(ax):
    ax.grid(axis="y", color=REJILLA, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(TINTA_SUAVE)
    ax.tick_params(colors=TINTA_SUAVE)


# ------------------------------------------------------------- 1) curvas de aprendizaje
evals = [pd.read_csv(r).assign(agente=partes(r)[0], semilla=partes(r)[1])
         for r in sorted(R.glob("agente_*_s*_evaluacion.csv"))]
if not evals:
    raise SystemExit("No hay resultados de entrenamiento. Corre primero 05_entrenar_agente.py")
evals = pd.concat(evals)
configs = {partes(r): json.loads(r.read_text()) for r in sorted(R.glob("agente_*_s*_config.json"))}

fig, ax = plt.subplots(figsize=(9, 5))
for agente, g in evals.groupby("agente"):
    curva = g.groupby("episodio").x_max_media.agg(["mean", "min", "max"])
    ax.plot(curva.index, curva["mean"], lw=2, color=COLOR[agente], label=NOMBRE[agente])
    ax.fill_between(curva.index, curva["min"], curva["max"], color=COLOR[agente], alpha=0.15, lw=0)
ax.axhline(comun.MITAD_NIVEL, ls="--", color=TINTA_SUAVE, lw=1, label="mitad del nivel")
c = next(iter(configs.values()), {})
if c.get("frac_final"):
    inicio = int(c["episodios"] * (1 - c["frac_final"]))
    ax.axvline(inicio, ls=":", color=TINTA_SUAVE, lw=1)
    ax.text(inicio, 1.01, "empieza el enfriamiento (bajan alfa y epsilon)", ha="center", va="bottom",
            fontsize=8, color=TINTA_SUAVE, transform=ax.get_xaxis_transform())
ax.set(xlabel="Episodios de entrenamiento", ylabel="Distancia máxima media en evaluación (px)")
ax.set_title("Curvas de aprendizaje (evaluación sin exploración; banda = mínimo y máximo de las semillas)",
             pad=18)
ax.legend(loc="lower right", frameon=False)
estilo(ax)
fig.savefig(R / "curvas_aprendizaje.png", dpi=120, bbox_inches="tight")

# ------------------------------------------- 2) tabla comparativa: tabla final vs. mejor
finales = []
for ruta in sorted(R.glob("agente_*_s*_final.csv")):
    agente, semilla = partes(ruta)
    finales.append(pd.read_csv(ruta).assign(agente=agente, semilla=semilla))
if not finales:
    raise SystemExit("No encontré agente_*_final.csv: vuelve a entrenar con la versión actual de "
                     "05_entrenar_agente.py (la evaluación final se agregó en el avance 3).")
finales = pd.concat(finales)

filas = []
for (agente, semilla), g in evals.groupby(["agente", "semilla"]):
    g = g.sort_values("episodio")
    llega = g[g.x_max_media >= comun.MITAD_NIVEL]
    ruta_res = R / f"agente_{agente}_s{semilla}_resumen.json"
    res = json.loads(ruta_res.read_text()) if ruta_res.exists() else {}
    fila = {"agente": agente, "semilla": semilla,
            "x_inicial": g.x_max_media.iloc[0],
            "episodios_hasta_mitad": llega.episodio.iloc[0] if len(llega) else np.nan,
            "episodio_mejor": res.get("episodio_mejor", np.nan)}
    for tabla, f in finales[(finales.agente == agente) & (finales.semilla == semilla)].groupby("tabla"):
        fila[f"x_media_{tabla}"] = f.x_max.mean()
        fila[f"completados_{tabla}"] = f.completado.mean()
    filas.append(fila)
tabla = pd.DataFrame(filas)

# ---------------------------------------------------- 3) hitos: agentes vs. persona
curva = joblib.load(R / "curva_humana.joblib") if (R / "curva_humana.joblib").exists() else None
humano = comun.leer_fotogramas()
humano = humano[~humano.tras_final]                 # hasta tocar la bandera
hitos = []
for ep, g in humano.groupby("episodio"):
    for d in comun.HITOS:
        hitos.append({"grupo": "Persona", "corrida": ep, "hito": d, "llega": 1.0,
                      "t_mediana": comun.tiempo_hasta(g.t, g.x, d)})
if curva is not None:
    t = np.linspace(0, humano.t.max(), 3000)
    x = curva["modelo"].predict(t.reshape(-1, 1))
    for d in comun.HITOS:
        hitos.append({"grupo": "Persona (curva)", "corrida": curva["nombre"], "hito": d,
                      "llega": float(np.isfinite(comun.tiempo_hasta(t, x, d))),
                      "t_mediana": comun.tiempo_hasta(t, x, d)})
for (agente, semilla, nombre_tabla), g in finales.groupby(["agente", "semilla", "tabla"]):
    for d in comun.HITOS:
        tiempos = g[f"t_{d}"]
        hitos.append({"grupo": f"{agente} {nombre_tabla}", "corrida": f"semilla {semilla}", "hito": d,
                      "llega": tiempos.notna().mean(), "t_mediana": tiempos.median()})
hitos = pd.DataFrame(hitos)
hitos.to_csv(R / "hitos.csv", index=False)

resumen_hitos = hitos.groupby(["grupo", "hito"]).agg(
    corridas=("corrida", "nunique"), llega_pct=("llega", lambda v: 100 * v.mean()),
    t_medio=("t_mediana", "mean"), t_min=("t_mediana", "min"), t_max=("t_mediana", "max")).reset_index()
resumen_hitos.to_csv(R / "hitos_resumen.csv", index=False)

# Figura de hitos: un panel por distancia; cada punto es una partida humana o la mediana de
# una semilla (relleno = mejor tabla, hueco = tabla final). A la derecha, % de partidas que llegan.
filas_fig = ["Persona", "A mejor", "A final", "B mejor", "B final"]
fig, ejes = plt.subplots(1, len(comun.HITOS), figsize=(13, 3.8), sharey=True,
                        gridspec_kw={"wspace": 0.3})
t_tope = np.nanmax(hitos.t_mediana.to_numpy()) * 1.08 if hitos.t_mediana.notna().any() else 30
for ax, d in zip(ejes, comun.HITOS):
    for y, grupo in enumerate(filas_fig):
        h = hitos[(hitos.grupo == grupo) & (hitos.hito == d)]
        if h.empty:
            continue
        agente = grupo[0] if grupo != "Persona" else None
        color = COLOR.get(agente, TINTA_SUAVE)
        relleno = color if (agente is None or grupo.endswith("mejor")) else "white"
        ax.scatter(h.t_mediana, np.full(len(h), y), s=64, color=relleno, edgecolor=color,
                   linewidth=1.8, zorder=3)
        ax.text(1.02, y, f"{100 * h.llega.mean():.0f} %", va="center", ha="left", fontsize=8,
                color=TINTA_SUAVE, transform=ax.get_yaxis_transform())
    if curva is not None:
        tc = hitos[(hitos.grupo == "Persona (curva)") & (hitos.hito == d)].t_mediana
        if len(tc) and np.isfinite(tc.iloc[0]):
            ax.axvline(tc.iloc[0], color=TINTA_SUAVE, ls="--", lw=1)
    ax.set_xlim(0, t_tope)
    ax.set_title(f"Llegar a {d:,} px".replace(",", " "), color=TINTA, fontsize=11)
    ax.set_xlabel("Segundos desde el inicio")
    estilo(ax)
    ax.grid(axis="x", color=REJILLA, lw=0.8)
ejes[0].set_yticks(range(len(filas_fig)), filas_fig)
ejes[0].invert_yaxis()
fig.suptitle("¿En qué segundo llega cada uno? (puntos: partidas de la persona y mediana de cada semilla; "
             "relleno = mejor tabla, hueco = final;\nlínea discontinua = curva de la regresión; "
             "% = partidas que llegan; la persona llega a 1 000 y 1 500 px por el atajo)",
             fontsize=9, color=TINTA_SUAVE, y=1.04)
fig.savefig(R / "hitos_vs_humano.png", dpi=120, bbox_inches="tight")

# ------------------------------- 4) trayectorias (mejor tabla) contra la curva humana
if curva is not None:
    fig, ax = plt.subplots(figsize=(9, 5))
    t_max, diferencias, rotulados = 0.0, [], set()
    for ruta in sorted(R.glob("agente_*_s*_trayectoria.csv")):
        tray = pd.read_csv(ruta)
        if "tabla" in tray:
            tray = tray[tray.tabla == "mejor"]
        if tray.empty:
            continue
        agente, semilla = partes(ruta)
        h = curva["modelo"].predict(tray[["t"]].to_numpy())
        diferencias.append({"agente": agente, "semilla": semilla,
                            "dif_media_vs_humano_px": float(np.mean(tray.x - h))})
        ax.plot(tray.t, tray.x, lw=2, alpha=0.85, color=COLOR[agente],
                label=None if agente in rotulados else f"{NOMBRE[agente]}, mejor tabla")
        ax.text(tray.t.iloc[-1], tray.x.iloc[-1], f" s{semilla}", fontsize=8, color=TINTA_SUAVE,
                va="center")
        rotulados.add(agente)
        t_max = max(t_max, tray.t.max())
    t = np.linspace(0, max(t_max, humano.t.max()), 300).reshape(-1, 1)
    ax.plot(t, curva["modelo"].predict(t), "--", color=TINTA, lw=2, label=f"persona ({curva['nombre']})")
    for d in comun.HITOS:
        ax.axhline(d, color=REJILLA, lw=1, zorder=0)
    ax.set(xlabel="Tiempo (s)", ylabel="Posición x (px)",
           title="Agentes (mejor tabla, sin espera inicial) vs. curva humana")
    ax.legend(fontsize=8, frameon=False)
    estilo(ax)
    fig.savefig(R / "agentes_vs_humano.png", dpi=120, bbox_inches="tight")
    if diferencias:
        tabla = tabla.merge(pd.DataFrame(diferencias), on=["agente", "semilla"], how="left")
else:
    print("Aviso: no encontré curva_humana.joblib; corre 03_regresion.py para comparar con el humano.")

tabla.to_csv(R / "comparacion_agentes.csv", index=False)
pd.set_option("display.width", 160)
print("Resultados por agente y semilla (evaluación final de 31 partidas):\n",
      tabla.round(2).to_string(index=False))
print("\nPromedio por agente:\n",
      tabla.drop(columns="semilla").groupby("agente").mean().round(2).to_string())
print("\nHitos (t_medio = promedio de las medianas por corrida, en segundos; llega_pct = % de partidas):\n",
      resumen_hitos.round(1).to_string(index=False))
print("\n(dif_media_vs_humano_px < 0 significa que el agente va por detrás del humano)")
print(f"Gráficos guardados en {R}")
