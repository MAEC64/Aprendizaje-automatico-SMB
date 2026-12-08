"""Paso 8: junta en un solo archivo todas las cifras que pide el reporte.

Corre los pasos 01 a 06 primero. Luego:
    python src/08_resumen_reporte.py
Resultado:
    resultados/reporte_cifras.md  (ábrelo y copia cada cifra en la sección indicada)
"""
import json
import re
from datetime import date

import pandas as pd

import comun

R = comun.RESULTADOS
salida = []


def escribir(texto=""):
    salida.append(texto)


def tabla_md(df):
    """Tabla en formato Markdown sin dependencias extra."""
    def fmt(v):
        return f"{v:,.1f}" if isinstance(v, float) else str(v)
    cols = list(df.columns)
    lineas = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lineas += ["| " + " | ".join(fmt(v) for v in fila) + " |" for fila in df.itertuples(index=False)]
    return "\n".join(lineas)


def leer_json(nombre):
    ruta = R / nombre
    return json.loads(ruta.read_text()) if ruta.exists() else {}


def leer_csv(nombre):
    ruta = R / nombre
    return pd.read_csv(ruta) if ruta.exists() else None


todo = comun.leer_fotogramas()                 # nivel 1-1, todos los fotogramas
df = todo[~todo.tras_final]                    # hasta la bandera
ctrl = todo[todo.con_control]
carga = leer_json("resumen_carga.json")
reg = leer_json("resumen_regresion.json")
consejos = leer_json("resumen_consejos.json")

escribir(f"# Cifras para el reporte (generado el {date.today()})")
escribir("Copia cada cifra en la sección del reporte con el mismo número.")

# ------------------------------------------------------------------ 3.3
escribir("\n## 3.3 Dataset utilizado")
ep = df.groupby("episodio").agg(resultado=("resultado", "first"), hasta_bandera_s=("t", "max"),
                                x_max=("x", "max"))
gan = ep[ep.resultado == "win"]
escribir(f"- Fotogramas del nivel {comun.NIVEL}: {len(todo):,} "
         f"(archivos de los niveles leídos: {carga.get('archivos_encontrados', 0):,}; "
         f"ilegibles: {carga.get('ilegibles', '?')})")
escribir(f"- Episodios del {comun.NIVEL}: {len(ep)} ({(ep.resultado == 'win').sum()} completados, "
         f"{(ep.resultado == 'fail').sum()} fallidos)")
if len(gan):
    escribir(f"- Llegan a la bandera entre los segundos {gan.hasta_bandera_s.min():.1f} y "
             f"{gan.hasta_bandera_s.max():.1f} (media {gan.hasta_bandera_s.mean():.1f} s)")
por_nivel = carga.get("por_nivel", {})
if por_nivel:
    escribir("- Niveles usados como consejos del agente B:\n")
    escribir(tabla_md(pd.DataFrame(
        [[n, v["episodios"], v["ganados"], v["fallidos"], v["filas"]] for n, v in por_nivel.items()],
        columns=["Nivel", "Episodios", "Completados", "Fallidos", "Fotogramas"])))
escribir(f"\n- Columnas de la tabla de trabajo ({len(todo.columns)}): " + ", ".join(todo.columns))
escribir("\nMuestra de la tabla (un fotograma por segundo de un episodio):\n")
cols = ["episodio", "fotograma", "t", "x", "en_aire", "velocidad", "estado", "accion",
        "accion_agente", "con_control"]
primero = todo[todo.episodio == todo.episodio.iloc[0]]
escribir(tabla_md(primero[cols].iloc[::60].head(5).round(2)))
if (R / "ejemplo_fotograma.png").exists():
    escribir("\nFotograma de ejemplo: `ejemplo_fotograma.png` (insértalo en 3.3 como figura).")

# ------------------------------------------------------------------ 3.4
escribir("\n## 3.4 Preparación de los datos")
n_desc = carga.get("acciones_descartadas", int((todo.accion_agente < 0).sum()))
n_fin = carga.get("fotogramas_tras_final", int(todo.tras_final.sum()))
n_sin = carga.get("fotogramas_sin_control", int((~todo.con_control).sum()))
n_antes = carga.get("fotogramas_antes_de_empezar", 0)
filas_prep = [
    ["Bytes extra en la RAM por el modo texto de Windows",
     "Se deshizo la conversión \\r\\n → \\n y se verificó mundo/nivel contra el nombre del archivo",
     f"{carga.get('ram_corregidas', '?'):,} fotogramas corregidos (todos los niveles); "
     f"{carga.get('incoherentes', '?')} incoherentes después de corregir"],
    ["Acciones que el agente no puede usar (izquierda, START, SELECT, saltar sin avanzar)",
     "Se marcaron con -1 y no se usan para los consejos",
     f"{n_desc:,} fotogramas del {comun.NIVEL} ({n_desc / len(todo):.1%})"],
    ["Animación del final del nivel (bandera y castillo): la persona ya no controla a Mario",
     "Se detecta con la RAM (Mario en el asta, 0x001D = 3) y se quita de la exploración, "
     "la regresión y los consejos",
     f"{n_fin:,} fotogramas del {comun.NIVEL} ({n_fin / len(todo):.1%})"],
    ["Otros momentos sin control (tuberías, Mario creciendo) y la espera antes de la primera pulsación",
     "Solo se usan fotogramas con 0x000E = 8 (control normal) y después del primer botón",
     f"{n_sin:,} fotogramas sin control en total (incluye la animación final y "
     f"{n_antes:,} antes de empezar)"],
    ["Cuarto secreto bajo tierra (la posición vuelve a 0)", "Se quitan solo esos momentos de la regresión",
     f"{reg.get('fotogramas_fuera_recorrido', '?'):,} fotogramas en "
     f"{reg.get('episodios_con_caida_x', '?')} episodios"],
    ["Fotogramas consecutivos casi idénticos",
     f"Regresión: 1 de cada {reg.get('cada_n_fotogramas', 10)}. Consejos: decisiones de 4 fotogramas "
     "(si la persona salta en cualquiera de los 4, la decisión es saltar)",
     f"Regresión: {reg.get('filas_antes_submuestreo', 0):,} → {reg.get('filas_usadas', 0):,} filas. "
     f"Consejos: {consejos.get('pares', 0):,} decisiones ({consejos.get('pares_con_salto', 0):,} con salto)"],
    ["Tiempo en escalas muy distintas para el polinomio",
     "Escalado MinMax dentro del pipeline (se ajusta solo con entrenamiento en cada pliegue)",
     "Sin fuga de información hacia validación"],
    ["RAM de 2 048 bytes, demasiado grande para una tabla Q",
     "Estado discreto: en el aire, distancia al enemigo, qué hay delante (libre, obstáculo bajo, "
     "obstáculo alto, hueco) y velocidad",
     f"{comun.N_ESTADOS} estados posibles; la persona pasó por "
     f"{consejos.get('estados_con_datos_solo_1_1', ctrl.estado.nunique())} en el {comun.NIVEL} y por "
     f"{consejos.get('estados_con_datos', '?')} en todo el mundo 1"],
    [f"En el {comun.NIVEL} la persona siempre toma el atajo y nunca salta el primer hueco",
     "Consejos de los niveles 1-1 a 1-4; en cada estado se usa solo el 1-1 si tiene al menos "
     f"{consejos.get('minimo_1_1', '?')} decisiones",
     f"{consejos.get('estados_solo_1_1', '?')} estados con consejos del 1-1 y "
     f"{consejos.get('estados_con_datos', 0) - consejos.get('estados_solo_1_1', 0)} completados con el "
     f"mundo 1 ({consejos.get('estados_con_hueco_con_datos', '?')} con un hueco delante)"],
]
escribir(tabla_md(pd.DataFrame(filas_prep, columns=["Situación detectada", "Tratamiento realizado",
                                                     "Resultado"])))

# ------------------------------------------------------------------ 3.5
escribir("\n## 3.5 Análisis exploratorio")
nombres = {-1: "descartada", **dict(enumerate(comun.ACCIONES))}
dist = ctrl.accion_agente.map(nombres).value_counts(normalize=True).mul(100).round(1)
escribir("Distribución de acciones de la persona en el 1-1, solo fotogramas con control (%): " +
         "; ".join(f"{k} {v}%" for k, v in dist.items()))
escribir(f"'nada' baja de {(todo.accion_agente == 0).mean():.1%} (todos los fotogramas) a "
         f"{(ctrl.accion_agente == 0).mean():.1%} (con control)")
frec = ctrl.estado.value_counts().head(3)
escribir("Estados más frecuentes: " +
         "; ".join(f"{comun.describir_estado(s)} ({n / len(ctrl):.1%})" for s, n in frec.items()))
escribir(f"Velocidad (RAM 0x0057, con control): media {ctrl.velocidad.mean():.1f}, "
         f"mediana {ctrl.velocidad.median():.0f}, máx. {ctrl.velocidad.max()}")
niveles = leer_csv("eda_consejos_por_nivel.csv")
if niveles is not None:
    escribir("\nQué hay delante de Mario en cada nivel (fotogramas con control):\n")
    escribir(tabla_md(niveles))
escribir("\nFiguras para insertar: `eda_curvas_avance.png`, `eda_acciones.png`, `eda_velocidad.png`")

# ------------------------------------------------------------------ 3.6
escribir("\n## 3.6 Diseño experimental")
rej = reg.get("rejilla", {})
escribir(f"- Regresión: {reg.get('episodios_entrenamiento', '?')} episodios de entrenamiento "
         f"({reg.get('filas_entrenamiento', 0):,} filas), {reg.get('episodios_prueba', '?')} reservado(s) "
         f"para prueba; validación cruzada GroupKFold en {reg.get('pliegues_validacion', '?')} pliegues; "
         f"semilla {reg.get('semilla', 0)}; grado {rej.get('grado', '?')}, nudos {rej.get('nudos', '?')}")
configs = sorted(R.glob("agente_*_s*_config.json"))
if configs:
    c = json.loads(configs[0].read_text())
    inicio = int(c["episodios"] * (1 - c.get("frac_final", 0)))
    escribir(f"- Q-learning: {c['episodios']} episodios por agente, gamma={c['gamma']}, "
             f"{c.get('n_estados', '?')} estados; epsilon {c['eps_ini']}→{c['eps_fin']} en el "
             f"{c['frac_eps']:.0%} de los episodios; enfriamiento desde el episodio {inicio}: alfa "
             f"{c['alfa']}→{c.get('alfa_min', c['alfa'])} y epsilon {c['eps_fin']}→{c.get('eps_min', c['eps_fin'])}; "
             f"acción repetida {c['repetir']} fotogramas; corte tras {c['paciencia']} decisiones sin "
             f"avanzar; evaluación cada {c['evaluar_cada']} episodios con {c['partidas_eval']} partidas "
             f"(se guarda la mejor tabla); evaluación final de {c.get('esperas_final', '?')} partidas "
             "por tabla (final y mejor)")
    escribir("- Corridas: " + ", ".join(p.name.replace("_config.json", "") for p in configs))

# ------------------------------------------------------------------ 3.7
escribir("\n## 3.7 Resultados")
val = leer_csv("regresion_validacion.csv")
if val is not None:
    escribir(f"\nRegresión (validación cruzada; modelo elegido: {reg.get('modelo_elegido', '?')}):\n")
    escribir(tabla_md(val))
    if reg.get("hiperparametro_en_borde"):
        escribir("\nAVISO: hiperparámetro en el borde de la rejilla: " + "; ".join(reg["hiperparametro_en_borde"]))
prueba = leer_csv("regresion_prueba.csv")
if prueba is not None:
    escribir(f"\nRegresión en la partida de PRUEBA ({', '.join(reg.get('episodios_usados_en_prueba', []))}), "
             "evaluada una sola vez con el modelo ya elegido:\n")
    escribir(tabla_md(prueba))

filas_rl = []
for ruta in sorted(R.glob("agente_*_s*_evaluacion.csv")):
    agente, semilla = re.match(r"agente_(\w)_s(\d+)_", ruta.name).groups()
    ev = pd.read_csv(ruta).sort_values("episodio")
    fin = leer_csv(f"agente_{agente}_s{semilla}_final.csv")
    res = leer_json(f"agente_{agente}_s{semilla}_resumen.json")
    etiqueta0 = ("Referencia: agente aleatorio (A sin entrenar)" if agente == "A"
                 else "B sin entrenar (solo consejos)")
    filas_rl.append([etiqueta0, semilla, 0, round(ev.x_max_media.iloc[0], 1),
                     f"{ev.completados.iloc[0]:.0%}"])
    if fin is not None:
        for tabla, g in fin.groupby("tabla", sort=False):
            ep_t = res.get("episodio_mejor", "?") if tabla == "mejor" else int(ev.episodio.iloc[-1])
            filas_rl.append([f"Agente {agente}, tabla {tabla}", semilla, ep_t, round(g.x_max.mean(), 1),
                             f"{g.completado.mean():.0%}"])
if filas_rl:
    escribir("\nQ-learning (distancia máxima media en px; sin entrenar: 10 partidas; tablas final y mejor: "
             "evaluación final):\n")
    escribir(tabla_md(pd.DataFrame(filas_rl, columns=["Modelo / configuración", "Semilla",
                                                       "Episodio de la tabla",
                                                       "Distancia media (px)", "Completados"])))
comp = leer_csv("comparacion_agentes.csv")
if comp is not None:
    escribir("\nComparación por corrida (06_evaluar.py):\n")
    escribir(tabla_md(comp.round(2)))
hitos = leer_csv("hitos_resumen.csv")
if hitos is not None:
    escribir("\nHitos: segundo en que se llega a cada distancia (t_medio = promedio de las medianas por "
             "corrida; llega_pct = % de partidas que llegan). La persona llega a 1 000 y 1 500 px por "
             "el atajo:\n")
    escribir(tabla_md(hitos.round(1)))
escribir("\nFiguras para insertar: `regresion_curvas.png`, `regresion_prueba.png`, `curvas_aprendizaje.png`, "
         "`agentes_vs_humano.png`, `hitos_vs_humano.png`")

(R / "reporte_cifras.md").write_text("\n".join(salida), encoding="utf-8")
print("\n".join(salida))
print(f"\nGuardado en {R / 'reporte_cifras.md'}")
