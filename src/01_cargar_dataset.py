"""Paso 1: convierte los PNG del dataset (niveles del mundo 1) en una tabla.

Se leen los niveles de comun.NIVELES_CONSEJOS: el 1-1 se usa para todo y los
demás solo como consejos del agente B (paso 4).

Cada PNG trae, DESPUÉS del bloque IEND, tres bloques de texto añadidos por
el script de captura: RAM (2048 bytes), BP1 (botones) y OUTCOME.

Sobre el error de la RAM (issue #4 del repositorio): el script de captura
abría el archivo en modo texto de Windows, que convierte cada byte 0x0A
("\\n") en 0x0D 0x0A ("\\r\\n"). Por eso a veces la RAM mide más de 2048
bytes. Lo corregimos deshaciendo esa conversión y comprobamos el resultado
comparando el mundo/nivel guardado en la RAM con el del nombre del archivo.

Uso:
    python src/01_cargar_dataset.py
Resultado:
    resultados/fotogramas_mundo1.parquet

Fotogramas en los que la persona no está jugando:
    tras_final       = animación del final del nivel: desde que Mario toca el asta
                       de la bandera (EN_AIRE = 3) o termina el castillo
                       (MODO_JUEGO = 2) hasta el fin de la partida
    antes_de_empezar = desde el inicio hasta que la persona presiona el primer
                       botón (tiempo de reacción; sin botones no hay nada que copiar)
    con_control      = jugador en estado normal (0x000E = 8; quita tuberías, muerte
                       y la pausa al crecer), ni tras_final ni antes_de_empezar
La regresión (paso 3) quita tras_final; la exploración (paso 2) y los consejos
(paso 4) usan solo los fotogramas con_control.
"""
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import comun

PATRON = re.compile(
    r"^(?P<usuario>.+)_(?P<sesion>[a-z0-9]+)_e(?P<ep>\d+)_(?P<mundo>\d)-(?P<nivel>\d)"
    r"_f(?P<fotograma>\d+)_a(?P<accion>\d+)_(?P<fecha>[\d_-]+?)(?:\.(?P<resultado>win|fail))?\.png$"
)
MARCAS = {"RAM": b"tEXtRAM\x00", "BP1": b"tEXtBP1\x00", "OUTCOME": b"tEXtOUTCOME\x00"}


def fin_del_png(datos):
    """Posición justo después del bloque IEND, recorriendo los bloques del PNG."""
    p = 8  # firma del PNG
    while p + 8 <= len(datos):
        largo = int.from_bytes(datos[p:p + 4], "big")
        tipo = datos[p + 4:p + 8]
        p += 12 + largo  # largo + tipo + datos + CRC
        if tipo == b"IEND":
            return p
    raise ValueError("PNG sin bloque IEND")


def deshacer_modo_texto(raw, largo_esperado):
    if len(raw) == largo_esperado:
        return raw
    return raw.replace(b"\r\n", b"\n")


def leer_metadatos(ruta):
    datos = Path(ruta).read_bytes()
    cola = datos[fin_del_png(datos):]
    i_ram, i_bp1, i_out = (cola.find(m) for m in MARCAS.values())
    if min(i_ram, i_bp1, i_out) < 0:
        return None
    ini_ram = i_ram + len(MARCAS["RAM"])
    # el dato termina 8 bytes antes de la siguiente marca (CRC falso + largo)
    ram_cruda = cola[ini_ram:i_bp1 - 8]
    corregida = len(ram_cruda) != 2048
    ram = deshacer_modo_texto(ram_cruda, 2048)
    bp1 = deshacer_modo_texto(cola[i_bp1 + len(MARCAS["BP1"]):i_out - 8], 1)
    ini_out = i_out + len(MARCAS["OUTCOME"])
    outcome = cola[ini_out:ini_out + 1]
    if len(ram) != 2048 or len(bp1) != 1:
        return None
    return np.frombuffer(ram, dtype=np.uint8), bp1[0], (outcome[0] if outcome else 0), corregida


def buscar_archivos():
    """Busca las carpetas de episodios de los niveles elegidos dentro de datos/."""
    archivos = []
    for carpeta, subcarpetas, nombres in os.walk(comun.DATOS):
        nombre = Path(carpeta).name + "_"
        if any(f"_{nivel}_" in nombre for nivel in comun.NIVELES_CONSEJOS):
            archivos += [Path(carpeta) / n for n in nombres if n.endswith(".png")]
    return archivos


def marcar_control(df):
    """Agrega tras_final, antes_de_empezar y con_control (ver el inicio del archivo)."""
    fin = (df.flotacion == comun.EN_ASTA) | (df.modo == comun.FIN_DEL_MUNDO)
    df["tras_final"] = fin.groupby(df.episodio).cummax()
    df["antes_de_empezar"] = ~(df.accion != 0).groupby(df.episodio).cummax()
    df["con_control"] = ((df.estado_jugador == comun.JUGADOR_NORMAL) & ~df.tras_final
                         & ~df.antes_de_empezar)
    return df


def main():
    archivos = buscar_archivos()
    if not archivos:
        raise SystemExit(f"No encontré PNG de los niveles {', '.join(comun.NIVELES_CONSEJOS)} "
                         f"dentro de {comun.DATOS}. ¿Descomprimiste data-smb.7z ahí?")
    print(f"Encontré {len(archivos)} fotogramas de los niveles {', '.join(comun.NIVELES_CONSEJOS)}.")

    filas, malos, incoherentes, corregidas = [], 0, 0, 0
    for ruta in tqdm(archivos, desc="Leyendo PNG"):
        m = PATRON.match(ruta.name)
        meta = leer_metadatos(ruta) if m else None
        if meta is None:
            malos += 1
            continue
        ram, bp1, outcome, corregida = meta
        corregidas += corregida
        mundo, nivel = int(m["mundo"]), int(m["nivel"])
        if ram[comun.MUNDO] + 1 != mundo or ram[comun.NIVEL_RAM] + 1 != nivel:
            incoherentes += 1
        accion = int(m["accion"])
        filas.append({
            "episodio": f"{m['usuario']}_{m['sesion']}_e{m['ep']}",
            "nivel": f"{mundo}-{nivel}",
            "fotograma": int(m["fotograma"]),
            "t": int(m["fotograma"]) / comun.FPS,
            "accion": accion,
            "accion_bp1": int(bp1),
            "accion_agente": comun.accion_humana_a_indice(accion),
            "x": comun.posicion_x(ram),
            "en_aire": int(ram[comun.EN_AIRE] != 0),
            "velocidad": int(np.int8(ram[comun.VEL_X])),
            "estado": comun.estado(ram),
            "estado_jugador": int(ram[comun.ESTADO_JUGADOR]),
            "flotacion": int(ram[comun.EN_AIRE]),
            "modo": int(ram[comun.MODO_JUEGO]),
            "resultado": m["resultado"] or {1: "fail", 2: "win"}.get(outcome, "?"),
            "archivo": str(ruta.relative_to(comun.DATOS)),
        })

    df = pd.DataFrame(filas).sort_values(["episodio", "fotograma"]).reset_index(drop=True)
    df = marcar_control(df)
    df.to_parquet(comun.TABLA_FOTOGRAMAS, index=False)

    # Resumen para el reporte (lo usa 08_resumen_reporte.py): totales del nivel del agente
    # y, aparte, de cada nivel de los consejos
    def resumir(d):
        por_ep = d.groupby("episodio").resultado.first()
        return {"filas": len(d), "episodios": int(d.episodio.nunique()),
                "ganados": int((por_ep == "win").sum()), "fallidos": int((por_ep == "fail").sum()),
                "acciones_descartadas": int((d.accion_agente < 0).sum()),
                "fotogramas_tras_final": int(d.tras_final.sum()),
                "fotogramas_antes_de_empezar": int(d.antes_de_empezar.sum()),
                "fotogramas_sin_control": int((~d.con_control).sum()),
                "fotogramas_sin_control_sin_botones": int((~d.con_control & (d.accion == 0)).sum())}

    del_nivel = df[df.nivel == comun.NIVEL]
    resumen = {"archivos_encontrados": len(archivos), "ilegibles": malos,
               "ram_corregidas": int(corregidas), "incoherentes": incoherentes,
               **resumir(del_nivel),
               "por_nivel": {n: resumir(g) for n, g in df.groupby("nivel")}}
    (comun.RESULTADOS / "resumen_carga.json").write_text(json.dumps(resumen, indent=2))

    # Fotograma de ejemplo para el reporte: episodio completado (si hay), cerca del segundo 5
    ejemplos = (del_nivel[del_nivel.resultado == "win"] if (del_nivel.resultado == "win").any()
                else del_nivel)
    fila = ejemplos.iloc[(ejemplos.fotograma - 300).abs().argmin()]
    shutil.copy(comun.DATOS / fila.archivo, comun.RESULTADOS / "ejemplo_fotograma.png")

    print(f"\nGuardé {len(df)} filas en {comun.TABLA_FOTOGRAMAS}")
    print(f"RAM corregidas (error de modo texto): {corregidas}")
    print(f"Archivos que no se pudieron leer: {malos}")
    print(f"Fotogramas cuyo mundo/nivel en RAM no coincide con el nombre: {incoherentes} "
          "(debería ser 0 o casi 0; si es alto, la RAM se está leyendo mal)")
    print(f"Coincidencia acción del nombre vs. BP1: {(df.accion == df.accion_bp1).mean():.1%}")
    tabla = df.groupby("episodio").agg(nivel=("nivel", "first"), resultado=("resultado", "first"),
                                        fotogramas=("fotograma", "max"), x_max=("x", "max"),
                                        tras_final=("tras_final", "sum"),
                                        antes_de_empezar=("antes_de_empezar", "sum"),
                                        sin_control=("con_control", lambda c: int((~c).sum())))
    print("\nEpisodios encontrados:\n", tabla.sort_values(["nivel", "episodio"]).to_string())
    t = resumen
    print(f"\nNivel {comun.NIVEL}: {t['fotogramas_tras_final']:,} fotogramas de la animación final "
          f"({t['fotogramas_tras_final'] / t['filas']:.1%}); {t['fotogramas_antes_de_empezar']:,} antes "
          f"de la primera pulsación; {t['fotogramas_sin_control']:,} sin control en total, de ellos "
          f"{t['fotogramas_sin_control_sin_botones']:,} sin botones")


if __name__ == "__main__":
    main()
