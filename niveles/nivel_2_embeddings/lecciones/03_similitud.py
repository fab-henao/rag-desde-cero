# %% [markdown]
# # Lección 3 · Similitud: coseno, producto punto y distancia
#
# **Objetivo:** escribir tu propia `similitud_coseno`, usarla con embeddings reales, construir una
# **matriz de similitud** con un mapa de calor, comprobar que `bge-m3` entiende varios idiomas y
# descubrir por qué nunca hay que mezclar modelos.
#
# **Tiempo estimado:** 55 minutos.
#
# **Qué necesitas encendido:** Ollama con `bge-m3`. (Opcional: `nomic-embed-text` para la última parte).

# %%
import sys

import matplotlib.pyplot as plt
import numpy as np

from comun import embed, modelos_instalados
from comun.config import DIR_SALIDAS, MODELO_EMBEDDINGS

DIR_SALIDAS.mkdir(exist_ok=True)
try:
    instalados = modelos_instalados()
except Exception as error:
    sys.exit(f"No pude conectar con Ollama ({error}). Ábrelo (o ejecuta `ollama serve`) y vuelve a intentarlo.")
print("Ollama responde. Modelo de embeddings:", MODELO_EMBEDDINGS)

# %% [markdown]
# ## 1. Tu propia similitud coseno
#
# Recuerda la fórmula de la lección 1: `cos = (a · b) / (|a| · |b|)`.
# La escribimos a mano, con un cuidado extra: si un vector mide 0 no se puede dividir.

# %%
def norma(v) -> float:
    v = np.asarray(v, dtype=np.float64)
    return float(np.sqrt(np.sum(v ** 2)))


def similitud_coseno(a, b) -> float:
    """1 = misma dirección, 0 = sin relación, -1 = opuestos."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = norma(a), norma(b)
    if na == 0 or nb == 0:
        raise ValueError("No se puede calcular el coseno con un vector de largo 0")
    return float(np.dot(a, b) / (na * nb))


print("Prueba con los vectores de la lección 1, [1,2] y [2,1]:", round(similitud_coseno([1, 2], [2, 1]), 3))

# %% [markdown]
# ## 2. Comparar palabras
#
# Ahora con embeddings de verdad. ¿"perro" se parece más a "gato" o a "impuesto"?

# %%
palabras = ["perro", "gato", "impuesto"]
v = embed(palabras)
print(f"perro vs gato    : {similitud_coseno(v[0], v[1]):.3f}")
print(f"perro vs impuesto: {similitud_coseno(v[0], v[2]):.3f}")
print()
print("Fíjate: incluso 'perro' vs 'impuesto' no da 0. Con bge-m3, textos sin relación")
print("suelen quedar entre 0.3 y 0.6. Lo que importa es el ORDEN, no el número absoluto.")

# %% [markdown]
# ## 2b. ¿Por qué "sin relación" no da 0? Embeddings reales vs. vectores al azar
#
# En la lección 1 (§8 y §9) viste que dos vectores **al azar** de 1024 dimensiones dan coseno ≈ 0.
# Los embeddings reales no: se **apiñan** todos en una zona del espacio, como un **cono** que sale
# del origen, en vez de repartirse por toda la esfera. A esto se le llama **anisotropía**
# ("no igual en todas las direcciones"); lo midió Kawin Ethayarajh en 2019 para BERT y GPT-2.
#
# ```
#   vectores al azar               embeddings reales (un "cono")
#        ↖  ↑  ↗                            ↗↗↑
#      ←    ●    →                          ●
#        ↙  ↓  ↘
#   apuntan a cualquier lado         todos apuntan "más o menos" igual
#   coseno típico ≈ 0                coseno típico ≈ 0,3 – 0,6
# ```
#
# Experimento: tomamos frases de los documentos de Nébula Café, elegimos **2.000 pares al azar**
# (semilla 42) y comparamos la distribución de sus cosenos con la de vectores gaussianos al azar.

# %%
from comun import cargar_documentos

oraciones = []
for doc in cargar_documentos():
    for linea in doc["texto"].replace(". ", ".\n").splitlines():
        linea = linea.strip(" -*#")
        if len(linea) > 30:
            oraciones.append(linea)
oraciones = oraciones[:200]
E = embed(oraciones)
E = E / np.linalg.norm(E, axis=1, keepdims=True)

rng_pares = np.random.default_rng(42)
i_par = rng_pares.integers(0, len(E), 3000)
j_par = rng_pares.integers(0, len(E), 3000)
distintos = i_par != j_par
i_par, j_par = i_par[distintos][:2000], j_par[distintos][:2000]
cos_reales = np.sum(E[i_par] * E[j_par], axis=1)

G = rng_pares.normal(size=(len(E), E.shape[1]))
G = G / np.linalg.norm(G, axis=1, keepdims=True)
cos_azar = np.sum(G[i_par] * G[j_par], axis=1)

print(f"{len(oraciones)} frases de Nébula, 2.000 pares al azar:")
print(f"  bge-m3           -> media {cos_reales.mean():.3f} | desviación {cos_reales.std():.3f} | "
      f"p5 {np.percentile(cos_reales, 5):.3f} | p95 {np.percentile(cos_reales, 95):.3f}")
print(f"  vectores al azar -> media {cos_azar.mean():.3f} | desviación {cos_azar.std():.3f}")
print(f"El vector promedio de bge-m3 mide {np.linalg.norm(E.mean(axis=0)):.2f} (si apuntaran a cualquier lado, mediría ≈ 0):")
print("todos comparten una 'dirección común'. Por eso un 0,45 en bge-m3 significa 'poco relacionado', no 'algo parecido'.")

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(cos_azar, bins=40, alpha=0.7, label=f"vectores al azar (media {cos_azar.mean():.2f})", color="tab:gray")
ax.hist(cos_reales, bins=40, alpha=0.7, label=f"bge-m3, frases de Nébula (media {cos_reales.mean():.2f})", color="tab:blue")
ax.set_xlabel("coseno entre dos textos elegidos al azar")
ax.set_ylabel("cantidad de pares")
ax.set_title("Anisotropía: los embeddings reales viven en un 'cono'")
ax.legend()
plt.savefig(DIR_SALIDAS / "n2_03_anisotropia.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Comparar frases de Nébula Café
#
# Lo realmente útil es comparar **frases**: una pregunta de un cliente contra trozos de los documentos.
# Usamos frases reales de las preguntas frecuentes, el menú y el manual de la máquina Vesta 3000.

# %%
pregunta = "¿Puedo llevar a mi perro?"
candidatas = [
    "Se admiten perros y gatos con correa o transportín en la terraza.",
    "El wifi es gratuito y la clave viene impresa en el ticket de compra.",
    "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $3.900.",
    "E-47: Fallo del caudalímetro del grupo 2.",
]
vectores = embed([pregunta] + candidatas)
consulta, docs = vectores[0], vectores[1:]

puntajes = [(similitud_coseno(consulta, d), texto) for d, texto in zip(docs, candidatas)]
print("Pregunta:", pregunta)
for puntaje, texto in sorted(puntajes, reverse=True):
    grados_txt = np.degrees(np.arccos(np.clip(puntaje, -1.0, 1.0)))  # el angulo_en_grados de la lección 1
    print(f"  {puntaje:.3f}  (≈ {grados_txt:4.1f}°)  {texto}")
print()
print("¡Esto es una búsqueda semántica en miniatura! El trozo correcto queda primero")
print("aunque no comparta casi ninguna palabra exacta con la pregunta ('llevar' vs 'se admiten').")
print("Los grados ayudan a la intuición: 0,9 ≈ 26°, 0,7 ≈ 46°, 0,5 = 60°. Incluso el 'mejor' resultado")
print("forma un ángulo bastante abierto; y lo que no tiene relación queda cerca de 60°, no de 90° (§2b).")

# %% [markdown]
# ## 4. Coseno, producto punto y distancia con vectores normalizados
#
# En la lección 2 viste que `bge-m3` entrega vectores de largo 1. Entonces:
# - el **producto punto** debería dar exactamente el **coseno**, y
# - la **distancia euclidiana** debería ordenar igual, pero al revés (menor = más parecido).
#   De hecho, para vectores de largo 1 se cumple `distancia² = 2 - 2·coseno`.

# %%
print(f"{'candidata':45s} {'coseno':>8s} {'punto':>8s} {'distancia':>10s} {'2-2cos':>8s}")
for d, texto in zip(docs, candidatas):
    cos = similitud_coseno(consulta, d)
    punto = float(np.dot(consulta, d))
    dist = norma(consulta - d)
    print(f"{texto[:45]:45s} {cos:8.3f} {punto:8.3f} {dist:10.3f} {2 - 2 * cos:8.3f}  (dist² = {dist ** 2:.3f})")
print()
print("Coseno y producto punto coinciden; la distancia ordena igual pero al revés.")

# %% [markdown]
# ### Si estiras algunos vectores → ¿cuál ranking cambia?
#
# Coseno y producto punto coinciden **solo** si todos los vectores miden 1. Hagamos trampa a propósito:
# multiplicamos por 3 los vectores de 2 frases (como si vinieran sin normalizar, por ejemplo del endpoint
# legado `/api/embeddings` de la lección 2) y comparamos el top-5 **antes** y **después**.

# %%
base_frases = oraciones[:40]  # frases de Nébula de la §2b
Vb = embed(base_frases)
Vb = Vb / np.linalg.norm(Vb, axis=1, keepdims=True)
q_vacaciones = embed("¿Cuántos días de vacaciones tengo?")[0]
orden_original = np.argsort(-(Vb @ q_vacaciones))[:5]
estirados = orden_original[[3, 4]]           # estiramos el 4.º y el 5.º del ranking original
V3 = Vb.copy()
V3[estirados] *= 3
top_punto_3 = np.argsort(-(V3 @ q_vacaciones))[:5]
top_coseno_3 = np.argsort(-((V3 / np.linalg.norm(V3, axis=1, keepdims=True)) @ q_vacaciones))[:5]
print("Top-5 original              :", orden_original.tolist())
print("Top-5 por PRODUCTO PUNTO (×3):", top_punto_3.tolist(), " <- los estirados", estirados.tolist(), "suben solo por ser largos")
print("Top-5 por COSENO (×3)        :", top_coseno_3.tolist(), " <- igual al original: el coseno ignora el largo")

# %% [markdown]
# ### Recortar o promediar vectores rompe la normalización
#
# Dos operaciones comunes dejan vectores que **ya no miden 1**:
# - **Truncar**: quedarse con las primeras 256 dimensiones (para ahorrar memoria).
# - **Promediar** dos vectores (por ejemplo, para representar un documento con dos frases).
#
# Después de cualquiera de las dos hay que **volver a normalizar** antes de usar producto punto.

# %%
v0, v1 = Vb[0], Vb[1]
truncado = v0[:256]
promedio_2 = (v0 + v1) / 2
print(f"Vector completo (1024)      : largo {np.linalg.norm(v0):.3f}")
print(f"Truncado a 256 dimensiones  : largo {np.linalg.norm(truncado):.3f}  <- ya no es 1")
print(f"Promedio de dos vectores    : largo {np.linalg.norm(promedio_2):.3f}  <- tampoco")
print(f"Renormalizados              : {np.linalg.norm(truncado / np.linalg.norm(truncado)):.3f} y "
      f"{np.linalg.norm(promedio_2 / np.linalg.norm(promedio_2)):.3f}")

# %% [markdown]
# ## 5. La matriz de similitud y su mapa de calor
#
# Una **matriz de similitud** compara todos contra todos. Si normalizamos cada fila,
# basta una multiplicación de matrices: `M @ M.T`. Fíjate en dos propiedades:
# la **diagonal vale 1** (cada frase consigo misma) y es **simétrica** (A vs B = B vs A).

# %%
frases = [
    "¿Puedo ir con mi mascota?",
    "Se admiten perros y gatos con correa.",
    "¿Cuánto cuesta el Café Aurora?",
    "El Café Aurora cuesta $3.900.",
    "La máquina muestra el error E-47.",
    "Fallo del caudalímetro del grupo 2.",
    "¿Cuántos días de vacaciones tengo?",
    "Cada persona tiene 15 días hábiles de vacaciones al año.",
]
M = embed(frases)
M = M / np.linalg.norm(M, axis=1, keepdims=True)  # normalizar cada fila (por si el modelo no lo hace)
S = M @ M.T

print("Forma de la matriz:", S.shape)
print("¿Diagonal = 1?", bool(np.allclose(np.diag(S), 1.0, atol=1e-4)))
print("¿Simétrica?", bool(np.allclose(S, S.T, atol=1e-6)))

fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(S, cmap="viridis", vmin=0.2, vmax=1.0)
etiquetas = [f[:28] for f in frases]
ax.set_xticks(range(len(frases)), etiquetas, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(frases)), etiquetas, fontsize=8)
for i in range(len(frases)):
    for j in range(len(frases)):
        ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="black" if S[i, j] > 0.7 else "white")
fig.colorbar(im, label="similitud coseno")
ax.set_title("Matriz de similitud (bge-m3)")
plt.savefig(DIR_SALIDAS / "n2_03_matriz_similitud.png", dpi=110, bbox_inches="tight")
plt.show()
print("Mapa de calor guardado en salidas/n2_03_matriz_similitud.png")

# Las parejas pregunta/respuesta están en posiciones (0,1), (2,3), (4,5), (6,7)
for i in range(0, len(frases), 2):
    fila = S[i].copy()
    fila[i] = -1  # ignorar la diagonal
    mejor = int(np.argmax(fila))
    estado = "correcto" if mejor == i + 1 else "¡ojo! no es su pareja"
    print(f"Lo más parecido a «{frases[i]}» es «{frases[mejor]}» ({S[i, mejor]:.2f}) -> {estado}")

# %% [markdown]
# ### `matriz @ consulta`: una consulta contra TODOS en una sola operación
#
# Si cada fila de `M` es un documento normalizado y `q` es la consulta normalizada, `M @ q` multiplica
# cada fila por `q`: el resultado es **un coseno por documento**, de una vez. Y `M @ M.T` hace lo mismo
# con todas las filas a la vez (la matriz de similitud). Es el corazón de la búsqueda "por fuerza bruta"
# del nivel 3.
#
# ```
#   M (8 × 1024)        q (1024)         M @ q (8)
#  ┌────────────┐      ┌───┐           ┌──────┐
#  │ doc 0 ──── │  @   │   │    =      │ 0.71 │  <- coseno(doc 0, q)
#  │ doc 1 ──── │      │ q │           │ 0.45 │
#  │ ...        │      │   │           │ ...  │
#  └────────────┘      └───┘           └──────┘
# ```
#
# Comprobemos que da lo mismo que un doble bucle de Python y comparemos el tiempo con las ~110 frases de la §2b.

# %%
import time

q_mascota = M[0]                     # "¿Puedo ir con mi mascota?" (ya normalizada)
cosenos_una_vez = M @ q_mascota      # 8 cosenos en una operación
print("M @ consulta ->", np.round(cosenos_una_vez, 3))
print("¿Coincide con la fila 0 de la matriz S?", bool(np.allclose(cosenos_una_vez, S[0], atol=1e-6)))

n_t = len(E)  # las frases de Nébula de la §2b (unas 110), ya normalizadas
inicio = time.perf_counter()
S_bucle = np.zeros((n_t, n_t))
for i in range(n_t):
    for j in range(n_t):
        S_bucle[i, j] = similitud_coseno(E[i], E[j])
t_bucle = time.perf_counter() - inicio

inicio = time.perf_counter()
S_matmul = E @ E.T
t_matmul = time.perf_counter() - inicio
print(f"\nMatriz {n_t}×{n_t} con doble bucle: {t_bucle:.2f} s")
print(f"Matriz {n_t}×{n_t} con E @ E.T    : {t_matmul:.4f} s  (unas {t_bucle / max(t_matmul, 1e-6):.0f} veces más rápido)")
print("¿Dan lo mismo?", bool(np.allclose(S_bucle, S_matmul, atol=1e-5)))

# %% [markdown]
# Mira la pareja del error **E-47**: aunque la encuentre, su similitud suele ser la más baja de las
# cuatro parejas. La pregunta habla de un código y la respuesta de un caudalímetro: el modelo no sabe
# que "E-47" *significa* "fallo del caudalímetro" (eso solo lo dice el manual). Volveremos a esto en la lección 5.
#
# ## 6. Un mapa para todos los idiomas
#
# `bge-m3` es **multilingüe**: aprendió a poner en el mismo lugar del mapa palabras de distintos idiomas
# que significan lo mismo. Así, una pregunta en inglés puede encontrar un documento en español.

# %%
idiomas = ["perro", "dog", "chien", "Hund", "gato", "cat", "impuesto", "tax"]
vi = embed(idiomas)
print("Similitud de 'perro' con:")
for palabra, vec in sorted(zip(idiomas[1:], vi[1:]), key=lambda t: -similitud_coseno(vi[0], t[1])):
    print(f"  {palabra:10s} {similitud_coseno(vi[0], vec):.3f}")

pregunta_en = "How much does the Café Aurora cost?"
ve = embed([pregunta_en] + candidatas)
mejor = max(range(len(candidatas)), key=lambda i: similitud_coseno(ve[0], ve[i + 1]))
print()
print(f"Pregunta en inglés: «{pregunta_en}»")
print(f"Trozo en español más parecido: «{candidatas[mejor]}»")

# %% [markdown]
# ## 7. Regla de oro: el mismo modelo para guardar y para buscar
#
# Cada modelo dibuja **su propio mapa**. La dimensión 5 de un modelo no tiene nada que ver con la
# dimensión 5 de otro. Vamos a simularlo: imagina un "modelo B" que aprendió exactamente lo mismo
# que `bge-m3`, pero ordenó sus 1024 coordenadas de otra forma.
#
# Ojo: es la versión **más suave** posible del problema. Dos modelos reales no solo "desordenan" las
# coordenadas: cada uno arma su mapa desde cero. Si con un simple reordenamiento ya sale basura,
# imagina con dos modelos distintos de verdad.

# %%
rng = np.random.default_rng(42)  # semilla fija: así todos vemos la misma permutación (lección 1, §9)
orden_modelo_b = rng.permutation(M.shape[1])  # el "modelo B" guarda las coordenadas en otro orden

pregunta_a = embed("¿Puedo ir con mi mascota?")[0]          # pregunta con bge-m3
doc_a = embed("Se admiten perros y gatos con correa.")[0]    # documento con bge-m3
doc_b = doc_a[orden_modelo_b]                                # el mismo documento "con el modelo B"

print("Pregunta (bge-m3) vs documento (bge-m3)  :", round(similitud_coseno(pregunta_a, doc_a), 3), " <- tiene sentido")
print("Pregunta (bge-m3) vs documento (modelo B):", round(similitud_coseno(pregunta_a, doc_b), 3), " <- basura: cerca de 0")
print("Si mezclas modelos, la búsqueda devuelve cualquier cosa ¡y no te avisa!")

# %% [markdown]
# ### Opcional: un segundo modelo real (`nomic-embed-text`)
#
# Si tienes `nomic-embed-text` instalado, compáralo con `bge-m3`. Verás que tiene **768** dimensiones
# (no se puede ni siquiera multiplicar con un vector de 1024) y que, al estar pensado sobre todo
# para inglés, no acerca tanto "perro" a "dog".
#
# **Ojo con los prefijos.** `nomic-embed-text` fue entrenado esperando una etiqueta delante de cada texto:
# `"search_query: "` delante de las **preguntas** y `"search_document: "` delante de los **documentos**.
# La familia E5 usa `"query: "` y `"passage: "`. `bge-m3` no necesita nada. Si te olvidas del prefijo
# **no hay ningún error**: solo resultados algo peores (en la lección 6 lo medirás).

# %%
hay_nomic = any(nombre.startswith("nomic-embed-text") for nombre in instalados)
if hay_nomic:
    vn = embed(["perro", "dog", "gato"], modelo="nomic-embed-text")
    vb = embed(["perro", "dog", "gato"])
    print("Dimensiones -> bge-m3:", vb.shape[1], "| nomic-embed-text:", vn.shape[1])
    print(f"bge-m3          : perro/dog = {similitud_coseno(vb[0], vb[1]):.3f} | perro/gato = {similitud_coseno(vb[0], vb[2]):.3f}")
    print(f"nomic-embed-text: perro/dog = {similitud_coseno(vn[0], vn[1]):.3f} | perro/gato = {similitud_coseno(vn[0], vn[2]):.3f}")
    try:
        similitud_coseno(vb[0], vn[1])
    except ValueError as error:
        print("Intentar comparar un vector de bge-m3 con uno de nomic da error:", error)

    # Prefijos: misma pregunta y documento, sin y con las etiquetas que nomic espera
    q_txt, d_txt = "¿Puedo llevar a mi perro?", "Se admiten perros y gatos con correa o transportín en la terraza."
    sin_pref = embed([q_txt, d_txt], modelo="nomic-embed-text")
    con_pref = embed(["search_query: " + q_txt, "search_document: " + d_txt], modelo="nomic-embed-text")
    print(f"\nnomic sin prefijos: {similitud_coseno(*sin_pref):.3f} | con prefijos: {similitud_coseno(*con_pref):.3f}"
          "  <- ningún error en ninguno de los dos casos")
else:
    print("No tienes 'nomic-embed-text' instalado: me salto esta parte (es opcional).")
    print("Si quieres probarla: ollama pull nomic-embed-text")

# %% [markdown]
# ### La versión real (y peligrosa): mismo tamaño, mapas distintos
#
# Con 1024 vs 768 el programa se cae, y eso es **bueno**: te enteras. El peligro aparece si alguien
# "arregla" el error **recortando** los vectores de `bge-m3` a 768 números para que "encajen" con los de
# `nomic-embed-text`. Ahora las cuentas funcionan... y los resultados son basura **sin ningún aviso**.
#
# Experimento: preguntas embebidas con **nomic** buscando entre frases embebidas con **bge-m3 recortado a 768**.

# %%
if hay_nomic:
    preguntas_mix = ["¿Puedo ir con mi mascota?", "¿Cuánto cuesta el Café Aurora?",
                     "La máquina muestra el error E-47.", "¿Cuántos días de vacaciones tengo?"]
    respuestas_mix = [frases[1], frases[3], frases[5], frases[7]]  # sus parejas de la §5
    otras_mix = oraciones[:26]  # frases de Nébula como distractoras
    docs_mix = respuestas_mix + otras_mix
    q_nomic = embed(preguntas_mix, modelo="nomic-embed-text")
    d_bge_768 = embed(docs_mix)[:, :768]
    d_bge_768 = d_bge_768 / np.linalg.norm(d_bge_768, axis=1, keepdims=True)  # renormalizar tras recortar
    d_nomic = embed(docs_mix, modelo="nomic-embed-text")

    def aciertos_top3(Q, D):
        Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        D = D / np.linalg.norm(D, axis=1, keepdims=True)
        return sum(int(i in np.argsort(-(D @ q))[:3]) for i, q in enumerate(Q))

    misma = [similitud_coseno(a, b) for a, b in zip(embed(respuestas_mix, modelo="nomic-embed-text"), d_bge_768[:4])]
    print(f"Coseno de la MISMA frase (nomic vs bge-m3[:768]): {np.round(misma, 3)}  <- ¡cerca de 0!")
    print(f"Top-3 correcto, nomic vs nomic          : {aciertos_top3(q_nomic, d_nomic)} de {len(preguntas_mix)}")
    print(f"Top-3 correcto, nomic vs bge-m3[:768]   : {aciertos_top3(q_nomic, d_bge_768)} de {len(preguntas_mix)}")
    print(f"Al azar se esperarían {len(preguntas_mix) * 3 / len(docs_mix):.1f} aciertos de {len(preguntas_mix)}: el resultado mezclado es puro azar.")
    print("Y Python no se quejó ni una vez. Regla: guarda junto al índice el NOMBRE del modelo que lo creó.")
else:
    print("Sin nomic-embed-text no puedo mostrar la versión real; la simulación de arriba enseña lo mismo.")

# %% [markdown]
# ## 8. Esto ya está en `comun`
#
# Lo que escribiste a mano ya existe en `comun.vectores` y lo usaremos así en los próximos niveles:
#
# ```python
# from comun import similitud_coseno, normalizar, matriz_similitud, top_k
# ```
#
# - `similitud_coseno(a, b)` -> un número.
# - `normalizar(m)` -> vectores de largo 1.
# - `matriz_similitud(vectores)` -> todos contra todos.
# - `top_k(consulta, vectores, k)` -> los k más parecidos (búsqueda exacta, la base del nivel 3).

# %%
from comun import matriz_similitud, top_k
from comun import similitud_coseno as coseno_comun

print("¿Mi coseno coincide con el de comun?", abs(similitud_coseno(consulta, docs[0]) - coseno_comun(consulta, docs[0])) < 1e-6)
print("¿Mi matriz coincide con la de comun?", bool(np.allclose(S, matriz_similitud(embed(frases)), atol=1e-5)))
print("top_k de la pregunta del perro:", [(candidatas[i][:30], round(s, 3)) for i, s in top_k(consulta, docs, k=2)])

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Agrega a `frases` una pareja nueva sacada de `datos/documentos/` (por ejemplo, sobre el programa de fidelidad Órbitas) y mira si se encuentran entre sí.
# 2. Cambia `pregunta` por "¿Dejan entrar animales?" o por "Can I bring my cat?". ¿Sigue ganando el trozo de mascotas?
# 3. En la sección 4, compara `coseno` con `punto` usando vectores **sin** normalizar (multiplica `d` por 3). ¿Cuál cambia y cuál no?
# 4. En el mapa de calor, cambia `vmin=0.2` por `vmin=0`. ¿Por qué todo se ve más "parecido"?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué la diagonal de la matriz de similitud siempre vale 1?
# 2. Si `bge-m3` devuelve vectores normalizados, ¿qué medida es la más barata de calcular y da el mismo orden que el coseno?
# 3. ¿Qué pasa si indexas los documentos con un modelo y haces las preguntas con otro?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque es la similitud de cada vector consigo mismo: ángulo 0°, coseno 1.
# 2. El producto punto: con vectores de largo 1 es exactamente el coseno (sin divisiones).
# 3. Los vectores viven en mapas distintos: o falla por dimensiones distintas, o devuelve resultados sin sentido sin avisar. Hay que recalcular todo con el mismo modelo.
#
# </details>
