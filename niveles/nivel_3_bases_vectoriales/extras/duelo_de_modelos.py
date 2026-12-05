# %% [markdown]
# # 🔎 Extra opcional · Duelo de costos entre modelos de embeddings
#
# **Objetivo:** comparar `bge-m3` (1024 dims), `nomic-embed-text` (768), `all-minilm` (384) y
# `qwen3-embedding:4b` (2560) en los ejes que **no** dependen de lo mismo:
#
# | Eje | Depende de... |
# |---|---|
# | Velocidad de **indexar** (embeber textos) | El tamaño del **modelo** (parámetros), los tokens, el lote y GPU/CPU |
# | Velocidad de **buscar** | La **dimensión** d de los vectores (N × d) |
# | **Memoria** de la colección | N × d × bytes por número |
# | **Disco / VRAM** del modelo | Parámetros × bits de sus pesos (lo que dice `ollama list`) |
# | **Idiomas** | Con qué datos se entrenó (bge-m3 es multilingüe) |
# | **Compatibilidad** | La colección queda fijada en `size = d`: no se mezclan modelos |
#
# Además: qué pasa si te quedas con **menos dimensiones** (truncar, PCA, proyección aleatoria) y la
# diferencia entre cuantizar los **pesos del modelo** y cuantizar los **vectores**.
#
# **No es parte del camino principal** del nivel 3. La calidad "de verdad" (con métricas sobre un
# set de evaluación) se mide en el nivel 5; aquí solo hay un mini marcador con la FAQ.
#
# **Necesitas encendido:** Ollama. Usa los modelos que tengas; se salta los que falten.
# Ejecútalo con `uv run python niveles/nivel_3_bases_vectoriales/extras/duelo_de_modelos.py`
# (tarda 2-3 minutos; `qwen3-embedding:4b` es el más lento en cargar).

# %%
import json
import re
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np

from comun import embed
from comun.config import ARCHIVO_EVALUACION, DIR_DOCUMENTOS, DIR_SALIDAS, OLLAMA_URL
from comun.llm import cliente_ollama

try:
    urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=3)
except Exception:
    raise SystemExit(f"No encuentro Ollama en {OLLAMA_URL}. Ábrelo (o ejecuta `ollama serve`) y reintenta.")
DIR_SALIDAS.mkdir(exist_ok=True)

# Prefijos que pide cada modelo (los de nomic y qwen3 están en sus fichas oficiales)
MODELOS = {
    "bge-m3": {"doc": "", "consulta": ""},
    "nomic-embed-text": {"doc": "search_document: ", "consulta": "search_query: "},
    "all-minilm": {"doc": "", "consulta": ""},
    "qwen3-embedding:4b": {"doc": "", "consulta": "Instruct: Given a customer question, retrieve the FAQ entry that answers it\nQuery: "},
}
instalados = {m.model: m for m in cliente_ollama.list().models}


def buscar_instalado(nombre: str):
    for clave, m in instalados.items():
        if clave == nombre or clave == f"{nombre}:latest":
            return m
    return None


MODELOS = {n: p for n, p in MODELOS.items() if buscar_instalado(n)}
print("Modelos que voy a comparar:", list(MODELOS))

# %% [markdown]
# ## 1. Los datos: la FAQ y preguntas en español y en inglés

# %%
texto = (DIR_DOCUMENTOS / "preguntas_frecuentes.md").read_text(encoding="utf-8")
fichas = []
for bloque in texto.split("\n## ")[1:]:
    pregunta, _, respuesta = bloque.partition("\n")
    fichas.append(f"{pregunta.strip()}\n{respuesta.strip()}")
titulos = [f.splitlines()[0] for f in fichas]

# (pregunta en español, la misma en inglés, índice de la ficha correcta)
CONSULTAS = [
    ("¿Puedo llevar a mi perro?", "Can I bring my dog?", 0),
    ("¿Dónde encuentro la contraseña de internet?", "Where can I find the internet password?", 1),
    ("¿Hay enchufes para cargar el notebook?", "Are there plugs to charge my laptop?", 2),
    ("¿Puedo apartar una mesa para el sábado?", "Can I book a table for Saturday?", 3),
    ("¿Cuántos puntos necesito para una bebida gratis?", "How many points do I need for a free drink?", 4),
    ("¿Aceptan tarjeta de crédito?", "Do you accept credit cards?", 5),
    ("¿Puedo ir en silla de ruedas?", "Is it wheelchair accessible?", 6),
    ("¿Organizan actividades para ver las estrellas?", "Do you organize stargazing activities?", 7),
]

# %% [markdown]
# ## 2. Medir cada modelo

# %%
rng = np.random.default_rng(0)
filas = []
for nombre, prefijos in MODELOS.items():
    embed("calentamiento", modelo=nombre)  # carga el modelo en memoria (la primera llamada es lenta)
    lote = [prefijos["doc"] + f for f in fichas] * 8  # 64 textos, en un solo lote
    tiempos = []
    for _ in range(3):  # 3 repeticiones y nos quedamos con la mediana
        inicio = time.perf_counter()
        embed(lote, modelo=nombre)
        tiempos.append(time.perf_counter() - inicio)
    s_indexar = float(np.median(tiempos))
    docs = embed([prefijos["doc"] + f for f in fichas], modelo=nombre)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    d = docs.shape[1]

    aciertos = {}
    for idioma, col in [("es", 0), ("en", 1)]:
        qs = embed([prefijos["consulta"] + c[col] for c in CONSULTAS], modelo=nombre)
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)
        top3 = np.argsort(-(qs @ docs.T), axis=1)[:, :3]
        aciertos[idioma] = sum(c[2] in fila for c, fila in zip(CONSULTAS, top3))

    base = rng.standard_normal((100_000, d), dtype=np.float32)  # para medir solo la búsqueda
    q = base[0]
    base @ q
    inicio = time.perf_counter()
    for _ in range(10):
        base @ q
    ms_buscar = (time.perf_counter() - inicio) * 100
    del base

    info = buscar_instalado(nombre)
    detalles = cliente_ollama.show(info.model).details
    filas.append({
        "modelo": nombre, "d": d, "s_indexar": s_indexar, "textos_s": len(lote) / s_indexar,
        "ms_buscar_100k": ms_buscar, "mb_1k": 1_000 * d * 4 / 1e6, "gb_1m": 1_000_000 * d * 4 / 1e9,
        "modelo_mb": info.size / 1e6, "parametros": detalles.parameter_size, "pesos": detalles.quantization_level,
        "dtype_vectores": str(docs.dtype), "es": aciertos["es"], "en": aciertos["en"],
    })
    print(f"[listo] {nombre}")

print(f"\n{'modelo':20s} {'d':>5s} {'indexar 64':>10s} {'textos/s':>9s} {'buscar 100k':>12s} {'1k vec':>8s} "
      f"{'1M vec':>8s} {'modelo':>9s} {'top-3 ES':>9s} {'top-3 EN':>9s}")
for f in filas:
    print(f"{f['modelo']:20s} {f['d']:>5d} {f['s_indexar']:>8.2f} s {f['textos_s']:>9.1f} {f['ms_buscar_100k']:>9.1f} ms "
          f"{f['mb_1k']:>5.1f} MB {f['gb_1m']:>5.2f} GB {f['modelo_mb']:>6.0f} MB {f['es']:>6d}/{len(CONSULTAS)} "
          f"{f['en']:>6d}/{len(CONSULTAS)}")

# %% [markdown]
# **Qué observar:**
#
# - **Indexar** depende del modelo, no de d: `all-minilm` (23 M de parámetros) vuela; `qwen3-embedding:4b`
#   (4.000 M) es lento aunque lo que importa al buscar sea su d.
# - **Buscar** depende de d: 2560 dims cuestan ~2,5 veces lo que 1024; 384 dims, ~3 veces menos.
# - **Memoria** con 1 M de vectores: 1024 → ~4,1 GB; 768 → ~3,1 GB; 384 → ~1,5 GB; 2560 → ~10,2 GB.
# - **Idiomas**: mira la columna EN. Un modelo entrenado casi solo en inglés puede fallar con
#   textos en español (y al revés).
# - **Compatibilidad**: cada modelo da vectores de otro tamaño y de otro "mapa". Cambiar de modelo
#   = crear otra colección y recalcular **todos** los embeddings.

# %%
fig, ejes = plt.subplots(1, 4, figsize=(16, 3.8))
nombres = [f["modelo"].split(":")[0] for f in filas]
for ax, (clave, titulo) in zip(ejes, [("textos_s", "Indexar: textos/s (más = mejor)"),
                                      ("ms_buscar_100k", "Buscar 100k: ms (menos = mejor)"),
                                      ("gb_1m", "Memoria 1 M vectores: GB"),
                                      ("modelo_mb", "Tamaño del modelo: MB")]):
    ax.bar(nombres, [f[clave] for f in filas], color=["#4b6cb7", "#c08552", "#2ca02c", "#9467bd"][: len(filas)])
    ax.set_title(titulo, fontsize=10)
    ax.tick_params(axis="x", rotation=30, labelsize=8)
fig.tight_layout()
ruta = DIR_SALIDAS / "n3_extra_duelo_de_modelos.png"
fig.savefig(ruta, dpi=110)
print("Gráfico guardado en", ruta)
plt.show()

# %% [markdown]
# ## 3. Cuantizar los **pesos del modelo** ≠ cuantizar los **vectores**
#
# Son dos cosas distintas que se confunden mucho:
#
# - **Pesos del modelo** (lo que dice `ollama show`): F16 = 2 bytes por parámetro, Q4_K_M ≈ 4-5
#   bits. Achica el modelo para que quepa en la VRAM. Sus vectores siguen saliendo en float32 (y
#   cambian un poquito respecto del modelo sin cuantizar).
# - **Vectores de tu colección** (lección 3 y 4): float32, float16, int8 o binario. Achica la base de datos.

# %%
print(f"{'modelo':20s} {'parámetros':>10s} {'pesos (ollama show)':>20s} {'tamaño':>9s} {'vectores que entrega':>21s} {'en tu colección':>16s}")
for f in filas:
    print(f"{f['modelo']:20s} {f['parametros']:>10s} {f['pesos']:>20s} {f['modelo_mb']:>6.0f} MB "
          f"{f['dtype_vectores'] + ' × ' + str(f['d']):>21s} {'lo que elijas':>16s}")

# %% [markdown]
# ## 4. Quedarse con menos dimensiones: truncar, PCA y proyección aleatoria
#
# - **Truncar** = quedarte con las primeras k dimensiones (`v[:k]`) y **renormalizar**. Solo
#   funciona bien si el modelo se entrenó para eso: **Matryoshka Representation Learning (MRL,
#   Kusupati y otros, 2022)**, que mete lo más importante en las primeras dimensiones, como las
#   muñecas rusas. `nomic-embed-text` v1.5 se entrenó así (768/512/256/128/64); `bge-m3`, no.
# - **PCA ajustada**: proyecta sobre las direcciones de mayor varianza de **tus** vectores. Sirve
#   con cualquier modelo, pero hay que **guardar la matriz** de proyección y aplicarla también a
#   **cada consulta**. Y necesita al menos tantos textos como dimensiones quieras conservar.
# - **Proyección aleatoria** (lema de **Johnson-Lindenstrauss**, 1984): multiplicar por una matriz
#   al azar conserva aproximadamente las distancias y **no necesita entrenamiento**.
#
# Dos medidas sobre las 68 frases de los documentos de Nébula:
#
# - **recall@10 frente a la versión completa**: de los 10 vecinos que da el vector entero, ¿cuántos
#   siguen apareciendo con el vector reducido? (mide cuánto se "deforma" el mapa).
# - **aciertos top-3**: para las preguntas de `datos/evaluacion.json`, ¿alguna de las 3 frases
#   encontradas contiene el dato correcto (`debe_contener`)? (mide si la búsqueda sigue sirviendo).

# %%
frases = []
for ruta_doc in sorted(DIR_DOCUMENTOS.glob("*.md")):
    for linea in ruta_doc.read_text(encoding="utf-8").splitlines():
        linea = re.sub(r"^[-*]\s+|\*\*", "", linea.strip())
        if len(linea) >= 25 and not linea.startswith(("#", "|")):
            frases.append(linea)
evaluacion = [e for e in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"] if e.get("fuente")]
preguntas = [e["pregunta"] for e in evaluacion]
print(f"{len(frases)} frases de los documentos y {len(preguntas)} preguntas con respuesta conocida.")


def aciertos_top3(F_red: np.ndarray, Q_red: np.ndarray) -> int:
    norm = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)
    top = np.argsort(-(norm(Q_red) @ norm(F_red).T), axis=1)[:, :3]
    return sum(any(e["debe_contener"] in frases[i] for i in fila) for e, fila in zip(evaluacion, top))


def recall_vs_completo(F: np.ndarray, Q: np.ndarray, F_red: np.ndarray, Q_red: np.ndarray, k: int = 10) -> float:
    norm = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)
    top_full = np.argsort(-(norm(Q) @ norm(F).T), axis=1)[:, :k]
    top_red = np.argsort(-(norm(Q_red) @ norm(F_red).T), axis=1)[:, :k]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(top_full, top_red)]))


curvas = {}
for nombre in [m for m in ["bge-m3", "nomic-embed-text"] if m in MODELOS]:
    pre = MODELOS[nombre]
    F = embed([pre["doc"] + f for f in frases], modelo=nombre)
    Q = embed([pre["consulta"] + p for p in preguntas], modelo=nombre)
    d = F.shape[1]
    ks = [k for k in [1024, 768, 512, 256, 128, 64, 32] if k <= d]
    curvas[nombre] = (ks, [recall_vs_completo(F, Q, F[:, :k], Q[:, :k]) for k in ks])
    v = F[0] / np.linalg.norm(F[0])
    print(f"\n{nombre}: truncar a k y renormalizar")
    for k, r in zip(*curvas[nombre]):
        print(f"   k = {k:4d}: recall@10 vs. completo = {r:.2f} | aciertos top-3 = {aciertos_top3(F[:, :k], Q[:, :k])}/{len(evaluacion)}"
              f" | memoria por millón de vectores = {k * 4 / 1000:.2f} GB")
    print(f"   Sin renormalizar, el largo de v[:128] es {np.linalg.norm(v[:128]):.2f} (no 1): el producto punto "
          "ya no es el coseno.")
    if nombre == "bge-m3":
        media = F.mean(axis=0)
        _, _, Vt = np.linalg.svd(F - media, full_matrices=False)  # PCA "a mano" con SVD
        for k in [64, 32]:
            P = Vt[:k].T  # matriz de proyección (d × k): ¡hay que guardarla!
            R = np.random.default_rng(0).standard_normal((d, k)) / np.sqrt(k)
            print(f"   k = {k} (recall@10 vs. completo / aciertos top-3): "
                  f"truncar = {recall_vs_completo(F, Q, F[:, :k], Q[:, :k]):.2f} / {aciertos_top3(F[:, :k], Q[:, :k])} | "
                  f"PCA = {recall_vs_completo(F, Q, (F - media) @ P, (Q - media) @ P):.2f} / {aciertos_top3((F - media) @ P, (Q - media) @ P)} | "
                  f"aleatoria = {recall_vs_completo(F, Q, F @ R, Q @ R):.2f} / {aciertos_top3(F @ R, Q @ R)}")
        print(f"   (PCA solo hasta k ≤ {len(frases)} aquí: no puede tener más componentes que textos de entrenamiento.)")

fig, ax = plt.subplots(figsize=(7, 4))
for nombre, (ks, recalls) in curvas.items():
    ax.plot(ks, recalls, "o-", label=nombre)
ax.set_xscale("log", base=2)
ax.set_xlabel("dimensiones que conservas (k)")
ax.set_ylabel("recall@10 vs. vector completo")
ax.set_title("Truncar dimensiones: nomic (entrenado con MRL) vs. bge-m3 (sin MRL)")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
ruta = DIR_SALIDAS / "n3_extra_truncar_dimensiones.png"
fig.savefig(ruta, dpi=110)
print("Gráfico guardado en", ruta)
plt.show()

# %% [markdown]
# **Qué observar (y por qué hay que medir):**
#
# - La teoría dice que un modelo entrenado con MRL (`nomic`) debería aguantar el truncado mejor que
#   uno sin MRL (`bge-m3`). **Con las 68 frases de Nébula, en nuestras mediciones la diferencia casi
#   no se ve**: los dos pierden de forma parecida al bajar de dimensiones, y `bge-m3` sigue acertando
#   más en español aun truncado. Con tan pocos textos las cifras son ruidosas: no generalices.
# - Con `bge-m3`, la **PCA ajustada** conserva bastante mejor el mapa que truncar o proyectar al azar
#   con pocas dimensiones (a cambio de guardar la matriz y aplicarla a cada consulta).
# - Truncar **sin renormalizar** deja vectores de largo < 1: si después usas producto punto como si
#   fuera coseno, los puntajes salen mal.
#
# Moraleja: "este modelo se puede truncar" es una promesa que se **comprueba con tus datos**.
