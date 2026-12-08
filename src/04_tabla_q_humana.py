"""Paso 4: construye la tabla Q inicial del agente B a partir de las partidas humanas.

Para cada estado s se calcula con qué frecuencia el humano eligió cada acción a,
y se usa Q0(s, a) = BONO * frecuencia(a | s). Así el agente B empieza
prefiriendo lo que haría una persona. Los estados que el humano nunca visitó
quedan en 0.

Se usan las partidas de todos los niveles del mundo 1 (comun.NIVELES_CONSEJOS):
en el 1-1 la persona siempre toma el atajo y nunca salta el primer hueco, pero
en el 1-2, 1-3 y 1-4 sí salta huecos. Solo cuentan los fotogramas en los que la
persona controla a Mario (sin la animación del final del nivel, tuberías, etc.).

Decisiones de 4 fotogramas: el agente elige una acción cada 4 fotogramas, así
que los fotogramas humanos se agrupan de 4 en 4. El estado es el del primer
fotograma y la acción es la del primer fotograma, salvo que la persona haya
saltado en cualquiera de los 4: entonces la decisión es ese salto. Tomar solo
1 fotograma de cada 4 perdía 3 de cada 4 saltos, porque el salto empieza en un
solo fotograma (en el borde de un hueco la persona parecía no saltar casi nunca).

Prioridad al 1-1: si la persona vivió una situación al menos --minimo-1-1 veces
en el 1-1, se usan solo esas jugadas; si no, las de todo el mundo 1. Así los
otros niveles completan lo que falta (huecos, por ejemplo) sin cambiar los
consejos que ya había para el 1-1. Si no, la espera de los otros niveles
(plataformas que suben y bajan, barras de fuego) haría que el agente B se
quedara quieto al empezar el 1-1.

Uso:
    python src/04_tabla_q_humana.py --bono 10
    python src/04_tabla_q_humana.py --bono 10 --minimo-1-1 0   # mezclar todos los niveles por igual
    python src/04_tabla_q_humana.py --bono 10 --niveles 1-1    # solo el 1-1 (como en el avance 2)
Resultados:
    resultados/q_inicial_humana.npy  (matriz de N_ESTADOS x 5 acciones)
    resultados/resumen_consejos.json
"""
import argparse
import json

import numpy as np

import comun

p = argparse.ArgumentParser()
p.add_argument("--bono", type=float, default=10.0,
               help="valor que recibe la acción favorita del humano (escala de la recompensa)")
p.add_argument("--niveles", nargs="+", default=list(comun.NIVELES_CONSEJOS),
               help="niveles cuyas partidas se usan como consejos")
p.add_argument("--minimo-1-1", type=int, default=5,
               help="jugadas del 1-1 en un estado para usar solo el 1-1 en ese estado (0 = mezclar todo)")
args = p.parse_args()

REPETIR = 4  # fotogramas que dura cada decisión del agente (igual que en 05_entrenar_agente.py)


def decisiones(fotogramas):
    """Agrupa los fotogramas de cada partida en decisiones de REPETIR fotogramas."""
    f = fotogramas.assign(decision=fotogramas.fotograma // REPETIR,
                          salto=fotogramas.accion_agente.where(
                              fotogramas.accion_agente.isin(comun.CON_SALTO)))
    d = f.groupby(["episodio", "decision"]).agg(
        nivel=("nivel", "first"), estado=("estado", "first"), con_control=("con_control", "first"),
        accion=("accion_agente", "first"), salto=("salto", "max"))
    d["accion_agente"] = d.salto.fillna(d.accion).astype(int)
    # Solo decisiones que empiezan con la persona en control y con una acción que el agente tiene
    return d[d.con_control & (d.accion_agente >= 0)].reset_index()


df = decisiones(comun.leer_fotogramas(args.niveles))


def contar(d):
    c = np.zeros((comun.N_ESTADOS, comun.N_ACCIONES))
    np.add.at(c, (d.estado.to_numpy(), d.accion_agente.to_numpy()), 1)
    return c


conteos = contar(df)
del_nivel = contar(df[df.nivel == comun.NIVEL])
usa_nivel = np.zeros(comun.N_ESTADOS, dtype=bool)
if args.minimo_1_1 > 0:
    usa_nivel = del_nivel.sum(axis=1) >= args.minimo_1_1
    conteos[usa_nivel] = del_nivel[usa_nivel]

totales = conteos.sum(axis=1, keepdims=True)
frecuencias = np.divide(conteos, totales, out=np.zeros_like(conteos), where=totales > 0)
q0 = args.bono * frecuencias
np.save(comun.RESULTADOS / "q_inicial_humana.npy", q0)

visitados = int((totales > 0).sum())
terreno = np.array([comun.partes_estado(s)[2] for s in range(comun.N_ESTADOS)])
con_hueco = int(((totales[:, 0] > 0) & (terreno == comun.HUECO)).sum())
print(f"Niveles usados: {', '.join(args.niveles)}")
print(f"Decisiones (estado, acción) usadas: {len(df):,} "
      f"({int(df.accion_agente.isin(comun.CON_SALTO).sum()):,} con salto)")
por_nivel = df.groupby("nivel").size()
print("Por nivel: " + ", ".join(f"{n}: {c:,}" for n, c in por_nivel.items()))
print(f"Estados con datos humanos: {visitados} de {comun.N_ESTADOS} "
      f"({con_hueco} de ellos con un hueco delante)")
if args.minimo_1_1 > 0:
    print(f"  {int(usa_nivel.sum())} con jugadas del {comun.NIVEL} (al menos {args.minimo_1_1}) y "
          f"{visitados - int(usa_nivel.sum())} completados con el resto del mundo 1")

print("\nAcción preferida por el humano en los estados más frecuentes:")
for s in np.argsort(-totales[:, 0])[:10]:
    if totales[s, 0] == 0:
        break
    a = int(q0[s].argmax())
    print(f"  {comun.describir_estado(s):60s} -> {comun.ACCIONES[a]} ({frecuencias[s, a]:.0%})")

print("\nConsejos en los estados con un hueco delante (los que le faltaban al agente B):")
huecos = [s for s in np.argsort(-totales[:, 0]) if terreno[s] == comun.HUECO and totales[s, 0] > 0]
for s in huecos[:8]:
    reparto = ", ".join(f"{comun.ACCIONES[a]} {frecuencias[s, a]:.0%}"
                        for a in np.argsort(-frecuencias[s]) if frecuencias[s, a] > 0)
    print(f"  {comun.describir_estado(s):60s} ({int(totales[s, 0])}): {reparto}")

resumen = {"niveles": args.niveles, "bono": args.bono, "pares": int(len(df)),
           "pares_con_salto": int(df.accion_agente.isin(comun.CON_SALTO).sum()),
           "pares_por_nivel": {n: int(c) for n, c in por_nivel.items()},
           "minimo_1_1": args.minimo_1_1, "estados_solo_1_1": int(usa_nivel.sum()),
           "estados_con_datos": visitados, "estados_con_hueco_con_datos": con_hueco,
           "estados_con_datos_solo_1_1": int((del_nivel.sum(axis=1) > 0).sum()),
           "n_estados": comun.N_ESTADOS}
(comun.RESULTADOS / "resumen_consejos.json").write_text(json.dumps(resumen, indent=2))
print(f"\nGuardado en {comun.RESULTADOS / 'q_inicial_humana.npy'}")
