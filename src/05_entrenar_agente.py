"""Paso 5: entrena un agente con Q-learning en el nivel 1-1.

    Agente A: tabla Q empieza en ceros (aprende desde cero).
    Agente B: tabla Q empieza con resultados/q_inicial_humana.npy (paso 4).

Regla de actualización (Q-learning):
    Q(s,a) <- Q(s,a) + alfa * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

Para que el agente no "olvide" al final del entrenamiento:
  * Mejor tabla: cada vez que la evaluación periódica mejora (más partidas
    terminadas y, si empata, más distancia) se guarda una copia de la tabla Q
    (_q_mejor.npy).
  * Enfriamiento: en el último tramo (--frac-final) la tasa de aprendizaje baja
    poco a poco de --alfa a --alfa-min y la exploración de --eps-fin a --eps-min.
  * Evaluación final: la tabla final y la mejor se juegan con las mismas 31
    esperas iniciales (0 a 30 fotogramas sin hacer nada). Es una evaluación
    nueva, así que la "mejor" no sale favorecida por haberse elegido con sus
    propias partidas. También se mide en qué segundo llega a cada distancia
    de comun.HITOS (500, 1 000 y 1 500 px) para compararlo con la persona.

Uso (cada combinación en su propia terminal para aprovechar varios núcleos):
    python src/05_entrenar_agente.py --agente A --semilla 0
    python src/05_entrenar_agente.py --agente B --semilla 0
Prueba rápida:
    python src/05_entrenar_agente.py --agente A --semilla 0 --episodios 50 --evaluar-cada 25
Resultados (en resultados/, con prefijo agente_<A|B>_s<semilla>):
    _config.json, _episodios.csv, _evaluacion.csv, _q.npy (final), _q_mejor.npy,
    _final.csv (evaluación final por partida), _resumen.json, _trayectoria.csv
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import comun


def argumentos():
    p = argparse.ArgumentParser()
    p.add_argument("--agente", choices=["A", "B"], required=True)
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--episodios", type=int, default=2000)
    p.add_argument("--alfa", type=float, default=0.1, help="tasa de aprendizaje")
    p.add_argument("--alfa-min", type=float, default=0.01,
                   help="tasa de aprendizaje al terminar el enfriamiento")
    p.add_argument("--gamma", type=float, default=0.9, help="factor de descuento")
    p.add_argument("--eps-ini", type=float, default=1.0)
    p.add_argument("--eps-fin", type=float, default=0.05)
    p.add_argument("--eps-min", type=float, default=0.01,
                   help="exploración al terminar el enfriamiento")
    p.add_argument("--frac-eps", type=float, default=0.6,
                   help="fracción de episodios en la que epsilon baja de eps-ini a eps-fin")
    p.add_argument("--frac-final", type=float, default=0.3,
                   help="fracción final de episodios en la que alfa y epsilon bajan poco a poco")
    p.add_argument("--repetir", type=int, default=4, help="fotogramas que dura cada acción")
    p.add_argument("--paciencia", type=int, default=60,
                   help="decisiones sin avanzar antes de cortar el episodio (Mario atascado)")
    p.add_argument("--evaluar-cada", type=int, default=100)
    p.add_argument("--partidas-eval", type=int, default=10)
    p.add_argument("--esperas-final", type=int, default=31,
                   help="partidas de la evaluación final (esperas iniciales 0, 1, 2, ...)")
    return p.parse_args()


def programa(ep, args):
    """Exploración (epsilon) y tasa de aprendizaje (alfa) del episodio ep (1..episodios)."""
    pasos_eps = max(1, int(args.episodios * args.frac_eps))
    eps = max(args.eps_fin, args.eps_ini - (args.eps_ini - args.eps_fin) * ep / pasos_eps)
    alfa = args.alfa
    inicio = int(args.episodios * (1 - args.frac_final))
    if ep > inicio:                          # enfriamiento: baja lineal hasta el último episodio
        f = (ep - inicio) / max(1, args.episodios - inicio)
        eps = min(eps, args.eps_fin + (args.eps_min - args.eps_fin) * f)
        alfa = args.alfa + (args.alfa_min - args.alfa) * f
    return eps, alfa


def mejor_accion(fila_q, rng):
    """argmax con desempate al azar (si no, con Q en ceros siempre elegiría 'nada')."""
    return int(rng.choice(np.flatnonzero(fila_q == fila_q.max())))


def jugar(env, q, args, rng, epsilon, alfa=0.0, guardar_trayectoria=False, noop_inicial=0):
    """Juega un episodio. Si alfa > 0, actualiza la tabla Q."""
    env.reset()
    for _ in range(noop_inicial):          # arranques distintos para evaluar
        env.step(0)
    ram = comun.ram_de(env)
    s = comun.estado(ram)
    total, x_max, sin_avance, fotograma = 0.0, 0, 0, 0
    trayectoria, info, terminal, fin, a_previa = [], {}, False, False, 0
    while not fin:
        a = int(rng.integers(comun.N_ACCIONES)) if rng.random() < epsilon else mejor_accion(q[s], rng)
        r = 0.0
        for a_fotograma in comun.acciones_por_fotograma(a, a_previa, ram, args.repetir):
            _, ri, term, trunc, info = env.step(a_fotograma)
            r += ri
            fotograma += 1
            if guardar_trayectoria:
                trayectoria.append((fotograma / comun.FPS, info["x_pos"]))
            if term or trunc:
                terminal, fin = term, True
                break
        s2 = comun.estado(ram)
        if info["x_pos"] > x_max:
            x_max, sin_avance = info["x_pos"], 0
        else:
            sin_avance += 1
        if sin_avance >= args.paciencia:
            fin = True                      # atascado: cortamos sin tratarlo como muerte
        if alfa > 0:
            objetivo = r if terminal else r + args.gamma * q[s2].max()
            q[s, a] += alfa * (objetivo - q[s, a])
        s, total, a_previa = s2, total + r, a
    return {"recompensa": total, "x_max": x_max, "completado": bool(info.get("flag_get", False)),
            "fotogramas": fotograma, "trayectoria": trayectoria}


def evaluacion_final(env, tablas, args, rng):
    """Juega cada tabla con las mismas esperas iniciales y mide los hitos de distancia."""
    filas, trayectorias = [], []
    for nombre, q in tablas.items():
        for espera in range(args.esperas_final):
            res = jugar(env, q, args, rng, 0.0, guardar_trayectoria=True,
                        noop_inicial=espera % 31)
            t, x = zip(*res["trayectoria"]) if res["trayectoria"] else ((), ())
            fila = {"tabla": nombre, "espera": espera, "x_max": res["x_max"],
                    "completado": res["completado"], "recompensa": res["recompensa"],
                    "segundos": res["fotogramas"] / comun.FPS}
            for d in comun.HITOS:
                fila[f"t_{d}"] = comun.tiempo_hasta(t, x, d)
            fila["t_meta"] = res["fotogramas"] / comun.FPS if res["completado"] else float("nan")
            filas.append(fila)
            if espera == 0:
                trayectorias += [{"tabla": nombre, "t": ti, "x": xi} for ti, xi in zip(t, x)]
    return pd.DataFrame(filas), pd.DataFrame(trayectorias)


def main():
    args = argumentos()
    rng = np.random.default_rng(args.semilla)
    prefijo = comun.RESULTADOS / f"agente_{args.agente}_s{args.semilla}"

    if args.agente == "B":
        q = np.load(comun.RESULTADOS / "q_inicial_humana.npy")
        if q.shape != (comun.N_ESTADOS, comun.N_ACCIONES):
            raise SystemExit(f"q_inicial_humana.npy mide {q.shape} y el estado ahora tiene "
                             f"{comun.N_ESTADOS} valores. Vuelve a correr 01, 02 y 04.")
    else:
        q = np.zeros((comun.N_ESTADOS, comun.N_ACCIONES))

    with open(f"{prefijo}_config.json", "w") as fh:  # configuración usada (para el reporte)
        json.dump({**vars(args), "n_estados": comun.N_ESTADOS}, fh, indent=2)

    env = comun.crear_entorno()
    env.reset(seed=args.semilla)
    registro, evaluaciones, inicio = [], [], time.time()
    mejor = {"clave": (-1.0, -1.0), "episodio": None, "q": q.copy()}

    def evaluar(ep):
        res = [jugar(env, q, args, rng, 0.0, noop_inicial=int(rng.integers(0, 31)))
               for _ in range(args.partidas_eval)]
        e = {"episodio": ep,
             "x_max_media": np.mean([r["x_max"] for r in res]),
             "x_max_mejor": max(r["x_max"] for r in res),
             "completados": np.mean([r["completado"] for r in res]),
             "recompensa_media": np.mean([r["recompensa"] for r in res])}
        clave = (e["completados"], e["x_max_media"])
        e["nueva_mejor"] = clave > mejor["clave"]
        if e["nueva_mejor"]:
            mejor.update(clave=clave, episodio=ep, q=q.copy())
            np.save(f"{prefijo}_q_mejor.npy", q)
        evaluaciones.append(e)
        print(f"[{args.agente} s{args.semilla}] ep {ep:5d} | eval x media {e['x_max_media']:7.1f} "
              f"| mejor {e['x_max_mejor']:5d} | completados {e['completados']:.0%} "
              f"| {time.time() - inicio:6.0f} s{'  <- nueva mejor tabla' if e['nueva_mejor'] else ''}",
              flush=True)

    evaluar(0)  # desempeño antes de entrenar (el agente B ya trae conocimiento humano)
    for ep in range(1, args.episodios + 1):
        epsilon, alfa = programa(ep, args)
        res = jugar(env, q, args, rng, epsilon, alfa)
        registro.append({"episodio": ep, "recompensa": res["recompensa"], "x_max": res["x_max"],
                         "completado": res["completado"], "epsilon": round(epsilon, 4),
                         "alfa": round(alfa, 4), "fotogramas": res["fotogramas"]})
        if ep % args.evaluar_cada == 0 or ep == args.episodios:
            evaluar(ep)
            pd.DataFrame(registro).to_csv(f"{prefijo}_episodios.csv", index=False)
            pd.DataFrame(evaluaciones).to_csv(f"{prefijo}_evaluacion.csv", index=False)
            np.save(f"{prefijo}_q.npy", q)

    # Evaluación final: tabla final vs. mejor tabla, con las mismas esperas iniciales
    print(f"[{args.agente} s{args.semilla}] evaluación final ({args.esperas_final} partidas por tabla; "
          f"mejor tabla del episodio {mejor['episodio']})", flush=True)
    finales, trayectorias = evaluacion_final(env, {"final": q, "mejor": mejor["q"]}, args, rng)
    env.close()
    finales.to_csv(f"{prefijo}_final.csv", index=False)
    trayectorias.to_csv(f"{prefijo}_trayectoria.csv", index=False)

    resumen = {"agente": args.agente, "semilla": args.semilla, "episodio_mejor": mejor["episodio"],
               "eval_en_mejor": {"completados": mejor["clave"][0], "x_max_media": mejor["clave"][1]},
               "segundos_entrenamiento": round(time.time() - inicio)}
    for nombre, g in finales.groupby("tabla"):
        resumen[nombre] = {"x_max_media": float(g.x_max.mean()), "completados": float(g.completado.mean()),
                           **{f"llega_{d}": float(g[f"t_{d}"].notna().mean()) for d in comun.HITOS}}
        print(f"  tabla {nombre:5s}: x media {g.x_max.mean():7.1f} | completados "
              f"{g.completado.mean():.0%} | llega a " +
              ", ".join(f"{d} px {g[f't_{d}'].notna().mean():.0%}" for d in comun.HITOS), flush=True)
    with open(f"{prefijo}_resumen.json", "w") as fh:
        json.dump(resumen, fh, indent=2)
    print(f"Listo. Archivos guardados con el prefijo {prefijo}_*")


if __name__ == "__main__":
    main()
