"""Funciones compartidas por todos los scripts del proyecto.

La idea clave: el dataset guarda la RAM de la consola (2048 bytes) y el
emulador nos da acceso a esa misma RAM. Por eso el estado del juego se
calcula con la MISMA función para las partidas humanas y para el agente.
Direcciones según https://datacrystal.tcrf.net/wiki/Super_Mario_Bros.:RAM_map
"""
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- rutas
RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datos"
RESULTADOS = RAIZ / "resultados"
RESULTADOS.mkdir(exist_ok=True)
# Fotogramas humanos de todos los niveles de NIVELES_CONSEJOS (columna "nivel")
TABLA_FOTOGRAMAS = RESULTADOS / "fotogramas_mundo1.parquet"

FPS = 60          # el juego corre a 60 fotogramas por segundo
NIVEL = "1-1"     # nivel que juega el agente (y el de la regresión)
# Niveles cuyas jugadas humanas se usan como consejos del agente B. El 1-1 no
# basta: la persona siempre toma el atajo y nunca salta el primer hueco; el
# 1-2 y el 1-3 sí tienen huecos y el 1-4 tiene fosos de lava.
NIVELES_CONSEJOS = ("1-1", "1-2", "1-3", "1-4")
MITAD_NIVEL = 1600  # x aproximada de la mitad del nivel 1-1 (la meta está cerca de x = 3160)
HITOS = (500, 1000, 1500)  # distancias (px) en las que se compara el tiempo agente vs. persona


def leer_fotogramas(niveles=(NIVEL,), solo_con_control=False):
    """Lee la tabla del paso 1 filtrada por nivel.

    solo_con_control=True deja solo los fotogramas en los que la persona
    controla a Mario y ya empezó a jugar (quita la animación del final del
    nivel, la entrada a tuberías, la muerte, la pausa al crecer y la espera
    antes de la primera pulsación).
    """
    import pandas as pd

    df = pd.read_parquet(TABLA_FOTOGRAMAS)
    df = df[df.nivel.isin(niveles)]
    if solo_con_control:
        df = df[df.con_control]
    return df.sort_values(["episodio", "fotograma"]).reset_index(drop=True)

# ------------------------------------------------------ direcciones RAM
PAGINA_X = 0x006D       # "página" (pantalla) en la que está Mario
X_PANTALLA = 0x0086     # x de Mario dentro de la página
Y_PANTALLA = 0x00CE     # y de Mario en pantalla (borde superior del sprite)
EN_AIRE = 0x001D        # 0 = en el suelo; 1, 2, 3 = en el aire / asta
VEL_X = 0x0057          # velocidad horizontal (con signo)
ENEMIGO_ACTIVO = 0x000F  # 5 bytes: 0x000F-0x0013
ENEMIGO_PAGINA = 0x006E  # 5 bytes: 0x006E-0x0072
ENEMIGO_X = 0x0087       # 5 bytes: 0x0087-0x008B
MAPA_BLOQUES = 0x0500    # 0x0500-0x069F: 2 páginas de 13 filas x 16 columnas
MUNDO = 0x075F           # mundo - 1
NIVEL_RAM = 0x075C       # nivel - 1
ESTADO_JUGADOR = 0x000E  # 8 = normal (la persona controla a Mario); otros = tubería, muerte, etc.
MODO_JUEGO = 0x0770      # 1 = jugando; 2 = fin del mundo (después del hacha del castillo)
JUGADOR_NORMAL = 8
EN_ASTA = 3              # valor de EN_AIRE mientras Mario baja por el asta de la bandera
FIN_DEL_MUNDO = 2        # valor de MODO_JUEGO al terminar el castillo (1-4)


def posicion_x(ram):
    """Posición horizontal de Mario en el nivel, en píxeles."""
    return int(ram[PAGINA_X]) * 256 + int(ram[X_PANTALLA])


def bloque(ram, x, y):
    """Valor del bloque en la posición (x del nivel, y de pantalla). 0 = vacío."""
    pagina = (x // 256) % 2
    col = (x % 256) // 16
    fila = (y - 32) // 16
    if not 0 <= fila < 13:
        return 0
    return int(ram[MAPA_BLOQUES + pagina * 208 + fila * 16 + col])


# --------------------------------------------------- estado discreto
# 2 (aire) x 5 (enemigo) x 4 (terreno) x 3 (velocidad) = 120 estados
NOMBRES_ENEMIGO = ["lejos/ninguno", "48-96 px", "16-48 px", "0-16 px", "encima"]
NOMBRES_TERRENO = ["libre", "obstáculo bajo", "obstáculo alto", "hueco"]
NOMBRES_VELOCIDAD = ["quieto", "lento", "rápido"]
N_ENEMIGO, N_TERRENO, N_VELOCIDAD = len(NOMBRES_ENEMIGO), len(NOMBRES_TERRENO), len(NOMBRES_VELOCIDAD)
N_ESTADOS = 2 * N_ENEMIGO * N_TERRENO * N_VELOCIDAD
LIBRE, OBSTACULO_BAJO, OBSTACULO_ALTO, HUECO = range(N_TERRENO)
BLOQUES_OBSTACULO_ALTO = 3  # desde 3 bloques por encima de los pies hay que mantener el salto


def rango_enemigo(ram, mx):
    """Distancia al enemigo activo más cercano por delante, en 5 rangos."""
    mejor = None
    for i in range(5):
        if ram[ENEMIGO_ACTIVO + i]:
            ex = int(ram[ENEMIGO_PAGINA + i]) * 256 + int(ram[ENEMIGO_X + i])
            dx = ex - mx
            if dx >= -16 and (mejor is None or dx < mejor):
                mejor = dx
    if mejor is None or mejor > 96:
        return 0
    if mejor > 48:
        return 1
    if mejor > 16:
        return 2
    if mejor >= 0:
        return 3
    return 4


def altura_obstaculo(ram, x, fila_y):
    """Bloques sólidos seguidos en la columna x, desde la fila del cuerpo de Mario hacia arriba.

    Es lo que a Mario le falta subir para pasar: frente a la tubería de 4
    bloques vale 4 desde el suelo, y va bajando mientras Mario sube en el salto.
    """
    alto = 0
    while alto < 6 and bloque(ram, x, fila_y - 16 * alto):
        alto += 1
    return alto


def hay_suelo_debajo(ram, x, fila_y):
    """¿Hay algún bloque en la columna x entre los pies de Mario y el fondo de la pantalla?"""
    return any(bloque(ram, x, y) for y in range(fila_y + 16, 32 + 13 * 16, 16))


def tipo_terreno(ram, mx):
    """Qué hay delante de Mario (16 a 32 px).

    0 = libre, 1 = obstáculo bajo (1-2 bloques), 2 = obstáculo alto (3 o más
    bloques, como las tuberías altas del 1-1), 3 = hueco: no hay nada debajo
    de los pies de Mario. Se mira debajo de los pies y no solo la fila inferior
    de la pantalla para que en las plataformas del 1-3 (que flotan sobre el
    vacío) "hueco" signifique el borde de la plataforma y no toda la plataforma.
    """
    fila_y = int(ram[Y_PANTALLA]) + 16           # fila del cuerpo de Mario
    for dx in (16, 32):
        if bloque(ram, mx + dx, fila_y) or bloque(ram, mx + dx, fila_y - 16):
            alto = altura_obstaculo(ram, mx + dx, fila_y)
            return OBSTACULO_ALTO if alto >= BLOQUES_OBSTACULO_ALTO else OBSTACULO_BAJO
    if any(not hay_suelo_debajo(ram, mx + dx, fila_y) for dx in (16, 32)):
        return HUECO
    return LIBRE


def rango_velocidad(ram):
    v = int(np.int8(ram[VEL_X]))
    if v <= 4:
        return 0
    return 1 if v <= 24 else 2


def estado(ram):
    """Convierte la RAM (2048 bytes) en un número de estado entre 0 y N_ESTADOS - 1."""
    mx = posicion_x(ram)
    aire = 1 if ram[EN_AIRE] != 0 else 0
    s = aire * N_ENEMIGO + rango_enemigo(ram, mx)
    s = s * N_TERRENO + tipo_terreno(ram, mx)
    return s * N_VELOCIDAD + rango_velocidad(ram)


def partes_estado(s):
    """(aire, enemigo, terreno, velocidad) de un número de estado."""
    s, vel = divmod(s, N_VELOCIDAD)
    s, ter = divmod(s, N_TERRENO)
    aire, ene = divmod(s, N_ENEMIGO)
    return aire, ene, ter, vel


def describir_estado(s):
    aire, ene, ter, vel = partes_estado(s)
    return (f"{'aire' if aire else 'suelo'}, enemigo {NOMBRES_ENEMIGO[ene]}, "
            f"{NOMBRES_TERRENO[ter]}, {NOMBRES_VELOCIDAD[vel]}")


def tiempo_hasta(t, x, distancia):
    """Primer instante (s) en que x llega a `distancia`; NaN si nunca llega."""
    t, x = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
    llega = np.flatnonzero(x >= distancia)
    return float(t[llega[0]]) if len(llega) else float("nan")


# ------------------------------------------------------------ acciones
# Mismo orden que gym_super_mario_bros.actions.RIGHT_ONLY
ACCIONES = ["nada", "derecha", "derecha+saltar", "derecha+correr", "derecha+correr+saltar"]
N_ACCIONES = len(ACCIONES)

CON_SALTO = {2: 1, 4: 3}   # acción con A -> la misma acción sin A


def acciones_por_fotograma(a, a_previa, ram, repetir):
    """Reparte una decisión del agente en `repetir` fotogramas.

    En la NES el salto se activa al PRESIONAR A, no al mantenerlo. Si A ya
    estaba pulsado en la decisión anterior y Mario está en el suelo, soltamos A
    durante el primer fotograma para que pueda volver a saltar. En el aire no se
    suelta, para no cortar la altura del salto.
    """
    if a in CON_SALTO and a_previa in CON_SALTO and ram[EN_AIRE] == 0:
        return [CON_SALTO[a]] + [a] * (repetir - 1)
    return [a] * repetir


# Bits del byte de acción del dataset (README del repositorio)
BIT_A, BIT_ARRIBA, BIT_IZQ, BIT_B = 128, 64, 32, 16
BIT_START, BIT_DER, BIT_ABAJO, BIT_SELECT = 8, 4, 2, 1


def accion_humana_a_indice(byte):
    """Traduce los botones del humano a una de las 5 acciones del agente.

    Devuelve -1 si la combinación no encaja (izquierda, START, SELECT,
    o saltar sin ir a la derecha).
    """
    if byte & (BIT_IZQ | BIT_START | BIT_SELECT):
        return -1
    der, a, b = bool(byte & BIT_DER), bool(byte & BIT_A), bool(byte & BIT_B)
    if not der:
        return 0 if not a else -1
    if a and b:
        return 4
    if b:
        return 3
    if a:
        return 2
    return 1


# ------------------------------------------------------------- entorno
def crear_entorno(modo_render=None):
    """Entorno del nivel 1-1 con las 5 acciones de RIGHT_ONLY.

    modo_render="human" abre una ventana para ver el juego (más lento).
    """
    import gymnasium as gym
    import gym_super_mario_bros  # noqa: F401  (registra los entornos)
    from gym_super_mario_bros.actions import RIGHT_ONLY
    from nes_py.wrappers import JoypadSpace

    env = gym.make(f"SuperMarioBros-{NIVEL}-v0", render_mode=modo_render)
    return JoypadSpace(env, RIGHT_ONLY)


def ram_de(env):
    """RAM actual del emulador (vista de numpy, 2048 bytes)."""
    return env.unwrapped.ram
