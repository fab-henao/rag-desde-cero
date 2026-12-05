# %% [markdown]
# # Lección 1 · Vectores sin miedo: flechas, largo y ángulo
#
# **Objetivo:** entender qué es un vector dibujándolo como una flecha, y calcular a mano
# su largo, el producto punto y el ángulo entre dos vectores. Todo lo que hagas aquí en 2D
# funciona igual con los 1024 números de un embedding.
#
# **Tiempo estimado:** 50 minutos (los bloques 🔎 Profundizar son opcionales).
#
# **Qué necesitas encendido:** nada. Solo Python, numpy y matplotlib (ya vienen en el proyecto).
#
# Ejecuta celda a celda en VS Code ("Run Cell") o todo de una vez con:
# `uv run python niveles/nivel_2_embeddings/lecciones/01_vectores_sin_miedo.py`

# %%
import matplotlib.pyplot as plt
import numpy as np

from comun.config import DIR_SALIDAS

DIR_SALIDAS.mkdir(exist_ok=True)
np.set_printoptions(precision=3, suppress=True)
print("Listo. Los gráficos se guardarán en:", DIR_SALIDAS)

# %% [markdown]
# ## 1. Un vector es una lista de números
#
# Imagina que estás en la plaza de Cerro Alegre y te dicen: "camina 4 cuadras al este y 3 al norte".
# Esas indicaciones son un vector: `[4, 3]`. Cada número es una **componente** (o **dimensión**).
#
# En Python puedes usar una lista normal, pero `numpy` te deja hacer cuentas con vectores enteros
# de una sola vez.

# %%
a = np.array([4, 3])
print("Vector a:", a)
print("Primera componente (este):", a[0])
print("Segunda componente (norte):", a[1])
print("Cantidad de dimensiones:", len(a))

# Con numpy, las operaciones se aplican componente a componente:
b = np.array([1, 2])
print("a + b =", a + b, " (caminar a y luego b)")
print("2 * a =", 2 * a, " (misma dirección, el doble de lejos)")

# %% [markdown]
# ## 1b. NumPy en 5 minutos: la matriz `(n, d)`
#
# Un embedding es un vector; **muchos** embeddings se guardan juntos en una **matriz**: una fila por
# texto y una columna por dimensión. Su forma (`shape`) se escribe `(n, d)`:
#
# ```
#              d = 1024 columnas (dimensiones)
#            ┌──────────────────────────────┐
#  texto 0   │ 0.01 -0.04  0.08 ...   0.02  │
#  texto 1   │ 0.02 -0.03  0.07 ...  -0.01  │   n filas (textos)
#  ...       │ ...                          │
#  texto n-1 │ ...                          │
#            └──────────────────────────────┘
# ```
#
# Tres palabras que verás en todo el curso:
# - `shape`: la forma, `(filas, columnas)` = `(n, d)`.
# - `dtype`: el **tipo de número** de cada casilla (`float32` = 4 bytes, `float16` = 2 bytes, `float64` = 8 bytes).
# - `nbytes`: cuánta memoria ocupa todo: `n × d × bytes por número`.
#
# Y la razón de usar numpy: hace la misma operación sobre toda la matriz **sin bucles de Python**
# (por dentro usa código en C). Midamos la diferencia con `time.perf_counter()`, un cronómetro de alta precisión.

# %%
import time

matriz_grande = np.zeros((10_000, 1024), dtype=np.float32)  # como 10.000 embeddings de bge-m3
print("shape :", matriz_grande.shape, " -> (n textos, d dimensiones)")
print("dtype :", matriz_grande.dtype)
print("nbytes:", f"{matriz_grande.nbytes:,}".replace(",", "."), "bytes",
      f"= 10.000 × 1024 × 4 = {10_000 * 1024 * 4 / 1e6:.1f} MB")

# Sumar 1 a cada número con un bucle de Python (solo las primeras 500 filas, ¡si no tarda demasiado!)
filas_bucle = 500
copia = matriz_grande[:filas_bucle].copy()
inicio = time.perf_counter()
for i in range(copia.shape[0]):
    for j in range(copia.shape[1]):
        copia[i, j] += 1
t_bucle = (time.perf_counter() - inicio) * (matriz_grande.shape[0] / filas_bucle)  # extrapolado a 10.000 filas

inicio = time.perf_counter()
sumada = matriz_grande + 1  # numpy: toda la matriz de una vez
t_numpy = time.perf_counter() - inicio

print(f"\nBucle de Python (estimado para 10.000 filas): {t_bucle:.2f} s")
print(f"numpy (matriz + 1)                         : {t_numpy:.4f} s")
print(f"numpy fue unas {t_bucle / t_numpy:.0f} veces más rápido. Por eso TODO el curso usa numpy.")

media_precision = matriz_grande.astype(np.float16)
print(f"\nEn float16 la misma matriz ocupa {media_precision.nbytes / 1e6:.1f} MB (la mitad): "
      "cada número usa 2 bytes en vez de 4, a cambio de menos decimales.")

# %% [markdown]
# ## 2. Dibujar vectores como flechas
#
# Un vector se dibuja como una flecha que sale del origen `(0, 0)` y termina en sus coordenadas.
# Vamos a dibujar tres: `a = [4, 3]`, `b = [1, 2]` y `c = [-2, 1]`.

# %%
c = np.array([-2, 1])

fig, ax = plt.subplots(figsize=(6, 5))
for vector, color, nombre in [(a, "tab:blue", "a"), (b, "tab:orange", "b"), (c, "tab:green", "c")]:
    ax.quiver(0, 0, vector[0], vector[1], angles="xy", scale_units="xy", scale=1, color=color, width=0.012)
    ax.annotate(f"{nombre} = {vector.tolist()}", vector, textcoords="offset points", xytext=(5, 5), fontsize=11)
ax.set_xlim(-3, 5.5)
ax.set_ylim(-1, 4.5)
ax.axhline(0, color="gray", lw=0.8)
ax.axvline(0, color="gray", lw=0.8)
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.set_title("Tres vectores en 2D")
plt.savefig(DIR_SALIDAS / "n2_01_flechas.png", dpi=110, bbox_inches="tight")
plt.show()
print("Gráfico guardado en salidas/n2_01_flechas.png")

# %% [markdown]
# ## 3. El largo de un vector (la norma)
#
# El largo de la flecha `[4, 3]` sale del teorema de Pitágoras: raíz de (4² + 3²) = raíz de 25 = **5**.
# Con más dimensiones es igual: elevas cada componente al cuadrado, sumas todo y sacas la raíz.
#
# A ese largo se le llama **norma** y se escribe `|a|`.

# %%
def norma(v) -> float:
    """Largo de un vector: raíz cuadrada de la suma de sus componentes al cuadrado."""
    v = np.asarray(v, dtype=float)
    return float(np.sqrt(np.sum(v ** 2)))


print("Largo de a = [4, 3]:", norma(a), " (Pitágoras: raíz de 16 + 9)")
print("Largo de b = [1, 2]:", round(norma(b), 3), " (raíz de 5)")
print("Comprobación con numpy (np.linalg.norm):", np.linalg.norm(a))

# %% [markdown]
# ## 4. El producto punto
#
# El **producto punto** multiplica componente a componente y suma los resultados:
#
# `a · b = a[0]*b[0] + a[1]*b[1] + ...`
#
# Es la operación más importante de este curso. Primero la hacemos con un bucle para que veas
# que no hay magia, y luego con `np.dot`.

# %%
def producto_punto(u, v) -> float:
    total = 0.0
    for x, y in zip(u, v):
        total += x * y
    return total


print("a · b a mano:", producto_punto(a, b), " (4*1 + 3*2 = 10)")
print("a · b con numpy:", np.dot(a, b))
print("a · c:", np.dot(a, c), " (4*-2 + 3*1 = -5, negativo: apuntan hacia lados bastante distintos)")

# %% [markdown]
# ## 5. El ángulo entre dos vectores: la similitud coseno
#
# El producto punto esconde un secreto geométrico:
#
# `a · b = |a| · |b| · cos(ángulo)`
#
# Si despejamos, obtenemos la **similitud coseno**:
#
# `cos(ángulo) = (a · b) / (|a| · |b|)`
#
# | ángulo | coseno | idea |
# |---|---|---|
# | 0° | 1 | misma dirección |
# | 90° | 0 | perpendiculares, "nada que ver" |
# | 180° | -1 | direcciones opuestas |

# %%
def similitud_coseno(u, v) -> float:
    return float(np.dot(u, v) / (norma(u) * norma(v)))


def angulo_en_grados(u, v) -> float:
    coseno = np.clip(similitud_coseno(u, v), -1.0, 1.0)  # clip evita errores de redondeo
    return float(np.degrees(np.arccos(coseno)))


pares = {
    "a=[4,3] y b=[1,2]": (a, b),
    "misma dirección [1,2] y [3,6]": (np.array([1, 2]), np.array([3, 6])),
    "perpendiculares [1,0] y [0,1]": (np.array([1, 0]), np.array([0, 1])),
    "opuestos [1,1] y [-1,-1]": (np.array([1, 1]), np.array([-1, -1])),
}
for nombre, (u, v) in pares.items():
    print(f"{nombre:32s} -> coseno = {similitud_coseno(u, v):6.3f} | ángulo = {angulo_en_grados(u, v):6.1f}°")

# %% [markdown]
# ### Si giras una flecha → ¿qué pasa con el producto punto y el coseno?
#
# Dejamos fija la flecha `fija = [1, 0]` y giramos otra de largo 1 desde 0° hasta 180°.
# Después repetimos con la flecha giratoria **3 veces más larga**.
#
# - **Antes (largo 1):** producto punto y coseno son la misma curva.
# - **Después (largo 3):** el producto punto se **triplica**; el coseno **no se mueve**.
#
# Conclusión: el producto punto mezcla dos cosas (ángulo **y** largo); el coseno solo mira el ángulo.

# %%
fija = np.array([1.0, 0.0])
grados = np.arange(0, 181, 5)
puntos_largo1, puntos_largo3, cosenos = [], [], []
for g in grados:
    giratoria = np.array([np.cos(np.radians(g)), np.sin(np.radians(g))])  # flecha de largo 1 a g grados
    puntos_largo1.append(np.dot(fija, giratoria))
    puntos_largo3.append(np.dot(fija, 3 * giratoria))
    cosenos.append(similitud_coseno(fija, 3 * giratoria))

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(grados, puntos_largo1, label="producto punto (largo 1)", lw=3, alpha=0.6)
ax.plot(grados, puntos_largo3, label="producto punto (largo × 3)", lw=2)
ax.plot(grados, cosenos, "--", label="coseno (largo 1 o × 3: igual)", color="black")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("ángulo entre las flechas (grados)")
ax.set_ylabel("valor")
ax.set_title("Girar una flecha: el coseno solo mira el ángulo")
ax.legend()
ax.grid(alpha=0.3)
plt.savefig(DIR_SALIDAS / "n2_01_giro.png", dpi=110, bbox_inches="tight")
plt.show()
for g in (0, 60, 90, 180):
    k = int(g / 5)
    print(f"{g:3d}° -> punto (largo 1) = {puntos_largo1[k]:5.2f} | punto (×3) = {puntos_largo3[k]:5.2f} | coseno = {cosenos[k]:5.2f}")

# %% [markdown]
# ### 🔎 Profundizar (opcional): los decimales del computador no son exactos
#
# Cada número de un embedding es un **número de punto flotante** (estándar **IEEE 754**, de 1985).
# En `float32` ocupa 4 bytes y guarda unos **7 dígitos fiables**; en `float64`, unos 16.
# El computador guarda los decimales en binario, y muchos (como 0,1) no tienen representación exacta,
# igual que 1/3 no la tiene en decimal (0,3333...).
#
# Consecuencias prácticas:
# 1. `0.1 + 0.2` no da exactamente `0.3`.
# 2. El coseno de un vector consigo mismo puede salir `1.0000001`, y `arccos` solo acepta valores
#    entre −1 y 1: devuelve `nan` ("no es un número"). Por eso `angulo_en_grados` usa `np.clip`, que
#    **recorta** el valor al rango [−1, 1]. Ese es el comentario "clip evita errores de redondeo".
# 3. Para comparar decimales se usa una **tolerancia**: `np.allclose(x, y)` responde "¿son iguales
#    salvo diferencias diminutas?" (por defecto, diferencia ≤ 1e-8 + 1e-5 × |y|).

# %%
print("0.1 + 0.2 =", 0.1 + 0.2, "| ¿== 0.3?", 0.1 + 0.2 == 0.3, "| ¿np.allclose?", np.allclose(0.1 + 0.2, 0.3))

with np.errstate(invalid="ignore"):  # silencia el aviso para que veas el resultado
    sin_clip = np.degrees(np.arccos(np.float64(1.0000001)))  # un coseno "un pelo" mayor que 1
print("arccos(1.0000001) sin clip ->", sin_clip, " (nan = 'no es un número': el cálculo se rompió)")
print("arccos(clip(1.0000001)) ->", np.degrees(np.arccos(np.clip(1.0000001, -1.0, 1.0))), "grados  <- arreglado")
print("En float32, el número siguiente a 1 es 1 +", np.finfo(np.float32).eps,
      "-> por eso solo hay unos 7 dígitos fiables")

v32 = np.array([0.1, 0.2, 0.3], dtype=np.float32)
v64 = v32.astype(np.float64)
print("Mismo vector en float32 y float64, ¿idénticos (==)?", bool(np.all(v32 == np.array([0.1, 0.2, 0.3]))),
      "| ¿allclose?", bool(np.allclose(v64, [0.1, 0.2, 0.3])))

# %% [markdown]
# ## 6. Coseno vs. distancia: ¿hacia dónde van o dónde terminan?
#
# La **distancia euclidiana** es el largo de la flecha que une las dos puntas: `|a - b|`.
#
# Analogía: dos personas salen de la plaza hacia el mismo lado; una camina 1 cuadra y otra 10.
# - El coseno pregunta "¿van hacia el mismo lado?" -> sí, coseno 1.
# - La distancia pregunta "¿terminaron cerca?" -> no, están a 9 cuadras.

# %%
corto = np.array([1, 2])
largo = np.array([10, 20])
print("Coseno entre [1,2] y [10,20]:", round(similitud_coseno(corto, largo), 3), " -> misma dirección")
print("Distancia entre [1,2] y [10,20]:", round(norma(corto - largo), 3), " -> pero terminan lejos")
print()
print("Recuerda: con el coseno, MÁS alto = más parecido.")
print("Con la distancia, MÁS bajo = más parecido.")

# %% [markdown]
# ### Otra distancia: Manhattan (L1), caminar por cuadras
#
# En Valparaíso no puedes atravesar los cerros en línea recta: caminas por las calles.
# - **Euclidiana (L2)**: la línea recta, "a vuelo de pájaro": `√(Δx² + Δy²)`.
# - **Manhattan (L1)**: la suma de las cuadras que caminas: `|Δx| + |Δy|`. Se llama así por
#   las calles en cuadrícula de Manhattan (Nueva York).
#
# ```
#   (4,3) ●            de (0,0) a (4,3):
#         ┃ ╱          L2 (recta)   = √(16 + 9) = 5
#         ┃╱           L1 (cuadras) = 4 + 3     = 7
#   ━━━━━━┛
#  (0,0)
# ```
#
# En ambas, **menor = más parecido**. ¿Ordenan igual que el coseno? Probémoslo con 10 vectores.

# %%
desde, hasta = np.array([0, 0]), np.array([4, 3])
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.plot([0, 4], [0, 3], lw=3, label=f"L2 (recta) = {np.linalg.norm(hasta - desde):.0f}")
ax.plot([0, 4, 4], [0, 0, 3], lw=3, ls="--", label=f"L1 (cuadras) = {np.sum(np.abs(hasta - desde)):.0f}")
ax.scatter([0, 4], [0, 3], s=60, color="black", zorder=3)
ax.set_xticks(range(6))
ax.set_yticks(range(5))
ax.grid(alpha=0.5)
ax.set_aspect("equal")
ax.legend(loc="upper left")
ax.set_title("Dos formas de medir la distancia")
plt.savefig(DIR_SALIDAS / "n2_01_l1_l2.png", dpi=110, bbox_inches="tight")
plt.show()

rng_rank = np.random.default_rng(7)
consulta_10 = rng_rank.normal(size=5)
diez = rng_rank.normal(size=(10, 5)) * rng_rank.uniform(0.3, 3, size=(10, 1))  # largos distintos a propósito
rank_cos = np.argsort([-similitud_coseno(consulta_10, v) for v in diez])
rank_l2 = np.argsort([np.linalg.norm(consulta_10 - v) for v in diez])
rank_l1 = np.argsort([np.sum(np.abs(consulta_10 - v)) for v in diez])
print("Orden por coseno :", rank_cos.tolist())
print("Orden por L2     :", rank_l2.tolist())
print("Orden por L1     :", rank_l1.tolist())
print("Sin normalizar, cada medida puede dar otro orden (el largo de los vectores influye en L1 y L2).")

diez_n = diez / np.linalg.norm(diez, axis=1, keepdims=True)  # cada fila dividida por su largo
consulta_n = consulta_10 / np.linalg.norm(consulta_10)
print("\nCon todo normalizado (largo 1):")
print("Orden por coseno :", np.argsort([-float(consulta_n @ v) for v in diez_n]).tolist())
print("Orden por L2     :", np.argsort([np.linalg.norm(consulta_n - v) for v in diez_n]).tolist(), " <- igual al coseno, siempre")
print("Orden por L1     :", np.argsort([np.sum(np.abs(consulta_n - v)) for v in diez_n]).tolist(), " <- casi siempre parecido, pero no está garantizado")

# %% [markdown]
# ## 7. Normalizar: todas las flechas de largo 1
#
# **Normalizar** es dividir un vector por su propio largo. Sigue apuntando al mismo lado,
# pero ahora mide exactamente 1. Todos los vectores normalizados terminan sobre un círculo de radio 1.
#
# El truco importante: si `|a| = |b| = 1`, el denominador del coseno vale 1, así que
# **coseno = producto punto**.

# %%
def normalizar(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / norma(v)


vectores = {"a": a, "b": b, "c": c, "largo": largo}
fig, ax = plt.subplots(figsize=(5.5, 5.5))
circulo = plt.Circle((0, 0), 1, fill=False, ls="--", color="gray")
ax.add_patch(circulo)
for nombre, v in vectores.items():
    vn = normalizar(v)
    ax.quiver(0, 0, vn[0], vn[1], angles="xy", scale_units="xy", scale=1, width=0.012)
    ax.annotate(nombre, vn, textcoords="offset points", xytext=(4, 4))
    print(f"{nombre:6s} {str(v.tolist()):10s} -> normalizado {np.round(vn, 3)} | largo {norma(vn):.3f}")
ax.set_xlim(-1.3, 1.3)
ax.set_ylim(-1.3, 1.3)
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.set_title("Vectores normalizados: todos miden 1")
plt.savefig(DIR_SALIDAS / "n2_01_normalizados.png", dpi=110, bbox_inches="tight")
plt.show()

an, bn = normalizar(a), normalizar(b)
print()
print("Coseno(a, b)                     :", round(similitud_coseno(a, b), 6))
print("Producto punto de los normalizados:", round(float(np.dot(an, bn)), 6), " <- ¡idéntico!")

# %% [markdown]
# ## 8. ¿Y con 1024 dimensiones?
#
# Todo lo anterior funciona igual con vectores enormes. No los podemos dibujar,
# pero las fórmulas no cambian. En la próxima lección verás que un embedding de `bge-m3`
# es justamente un vector de 1024 números.

# %%
rng = np.random.default_rng(42)
grande_1 = rng.normal(size=1024)
grande_2 = grande_1 + rng.normal(scale=0.5, size=1024)  # parecido a grande_1, con "ruido"
grande_3 = rng.normal(size=1024)  # otro vector al azar, sin relación

print("Dimensiones:", grande_1.shape)
print("Coseno grande_1 vs grande_2 (parecidos):", round(similitud_coseno(grande_1, grande_2), 3))
print("Coseno grande_1 vs grande_3 (al azar)  :", round(similitud_coseno(grande_1, grande_3), 3))
print("Dos vectores al azar en muchas dimensiones casi siempre son casi perpendiculares (coseno cerca de 0).")
print("(Guarda este dato: en la lección 3 verás que los embeddings REALES no se comportan así.)")

# %% [markdown]
# ## 9. Leer experimentos: semilla, media, desviación y percentiles
#
# Arriba usamos `np.random.default_rng(42)`. ¿Qué es ese 42?
#
# - Los números "al azar" del computador salen de una fórmula que parte de un número inicial,
#   la **semilla** (*seed*). **Misma semilla → mismos números.** Sin semilla, cada corrida cambia.
# - Fijamos la semilla para que el experimento sea **reproducible**: tú y yo vemos las mismas cifras
#   y el texto de la lección coincide con lo que imprime tu computador. Por eso la sección 8 de esta
#   lección y la sección 7 de la lección 3 usan `default_rng(42)`. El 42 no tiene nada especial
#   (es un chiste de *La guía del autoestopista galáctico*); cualquier número fijo sirve.
#
# Y como muchos experimentos del curso dan **muchos** números (por ejemplo, 2.000 cosenos), hay que
# resumirlos:
#
# | Medida | Qué dice | Cómo |
# |---|---|---|
# | **media** | el valor típico | `np.mean(x)` |
# | **desviación estándar** | cuánto se alejan los valores de la media | `np.std(x)` |
# | **p50 (mediana)** | la mitad de los valores está por debajo | `np.percentile(x, 50)` |
# | **p95** | el 95 % está por debajo: casi el peor caso | `np.percentile(x, 95)` |
# | **histograma** | dibuja cuántos valores caen en cada tramo | `plt.hist(x)` |

# %%
sin_semilla_1 = np.random.default_rng().normal(size=3)
sin_semilla_2 = np.random.default_rng().normal(size=3)
con_semilla_1 = np.random.default_rng(42).normal(size=3)
con_semilla_2 = np.random.default_rng(42).normal(size=3)
print("Sin semilla, corrida 1:", sin_semilla_1, "| corrida 2:", sin_semilla_2, "-> distintas")
print("Con semilla 42, corrida 1:", con_semilla_1, "| corrida 2:", con_semilla_2, "-> ¡idénticas!")

# 2.000 cosenos entre pares de vectores al azar de 1024 dimensiones (como en la sección 8)
rng_exp = np.random.default_rng(42)
A = rng_exp.normal(size=(2000, 1024))
B = rng_exp.normal(size=(2000, 1024))
cosenos_azar = np.sum(A * B, axis=1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
media, desv = cosenos_azar.mean(), cosenos_azar.std()
p50, p95 = np.percentile(cosenos_azar, [50, 95])
print(f"\n2.000 pares al azar -> media {media:.3f} | desviación {desv:.3f} | p50 {p50:.3f} | p95 {p95:.3f}")
print(f"Casi todos quedan entre {media - 2 * desv:.2f} y {media + 2 * desv:.2f} (media ± 2 desviaciones).")

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(cosenos_azar, bins=40, color="tab:gray", alpha=0.8)
ax.axvline(media, color="black", label=f"media = {media:.3f}")
ax.axvline(p50, color="tab:blue", ls="--", label=f"p50 = {p50:.3f}")
ax.axvline(p95, color="tab:red", ls="--", label=f"p95 = {p95:.3f}")
ax.set_xlabel("coseno entre dos vectores al azar (1024 dims)")
ax.set_ylabel("cantidad de pares")
ax.set_title("Histograma: así se lee un experimento con muchos números")
ax.legend()
plt.savefig(DIR_SALIDAS / "n2_01_histograma_percentiles.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Cambia `b` por `[8, 6]`. ¿Qué pasa con el coseno entre `a` y `b`? ¿Y con la distancia?
# 2. Busca un vector que tenga coseno exactamente 0 con `a = [4, 3]` (pista: intercambia y cambia un signo).
# 3. En la sección 8, cambia `scale=0.5` por `scale=2.0`. ¿Sube o baja la similitud? ¿Por qué?
# 4. Calcula a mano (en papel) el coseno entre `[1, 2]` y `[2, 1]` y compruébalo con el código.
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué el coseno entre `[1, 2]` y `[10, 20]` es 1 aunque los vectores sean de distinto largo?
# 2. Si dos vectores están normalizados, ¿por qué basta con el producto punto para conocer su coseno?
# 3. Con la distancia euclidiana, ¿el valor más parecido es el más alto o el más bajo?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque el coseno solo mira el ángulo, y `[10, 20]` es `[1, 2]` multiplicado por 10: misma dirección, ángulo 0°.
# 2. Porque el coseno es `(a·b) / (|a|·|b|)` y, si ambos largos valen 1, el denominador es 1.
# 3. El más bajo: distancia 0 significa que las puntas coinciden.
#
# </details>
