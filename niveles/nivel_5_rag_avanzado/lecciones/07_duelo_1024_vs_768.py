# %% [markdown]
# # Lección 7 · Duelo de modelos: bge-m3 (1024 dims) vs nomic-embed-text (768 dims)
#
# **Objetivo:** decidir qué modelo de embeddings usar **midiendo**, no por la ficha técnica.
# Vas a guardar los dos embeddings de cada trozo en **una sola colección** de Qdrant (vectores con
# nombre, *named vectors*), evaluarlos con la misma función `evaluar_buscador` del ejercicio 5.4 y
# terminar con una **ficha de una página** que resume calidad y costo.
#
# **Tiempo estimado:** 40 minutos.
#
# **Necesitas encendido:** Ollama (con `bge-m3` y `nomic-embed-text`) y Qdrant. Si falta
# `nomic-embed-text`, instálalo con `ollama pull nomic-embed-text` (pesa unos 270 MB).
#
# Dos ideas que te llevas de esta lección:
# 1. **Más dimensiones no es mejor por defecto.** La dimensión dice cuánto **ocupa** un vector, no
#    cuánto **entiende** el modelo. Lo que manda es cómo fue entrenado (idiomas, datos, tarea).
# 2. **Cada modelo trae su manual de uso.** `nomic-embed-text` fue entrenado con **prefijos**
#    (`search_query: ` para preguntas y `search_document: ` para trozos). Si los olvidas, no hay error:
#    solo empeora en silencio.

# %%
import importlib.util
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from qdrant_client.models import Distance, PointStruct, VectorParams

from comun import cargar_documentos, embed, modelos_instalados, trocear_documentos
from comun.config import ARCHIVO_EVALUACION, DIR_NIVELES, DIR_SALIDAS

DIR_NIVEL = DIR_NIVELES / "nivel_5_rag_avanzado"
BGE, NOMIC = "bge-m3", "nomic-embed-text"


def comprobar_servicios() -> None:
    try:
        modelos = {m.split(":")[0] for m in modelos_instalados()}
    except Exception:
        print("❌ No puedo conectar con Ollama. Ábrelo (o ejecuta `ollama serve`) y vuelve a correr la lección.")
        sys.exit(1)
    if BGE not in modelos:
        print(f"❌ Falta {BGE}. Ejecuta: ollama pull {BGE}")
        sys.exit(1)
    try:
        from comun.base_vectorial import cliente_qdrant

        cliente_qdrant().get_collections()
    except Exception:
        print("❌ No puedo conectar con Qdrant. Desde la raíz del curso ejecuta: docker compose up -d")
        sys.exit(1)
    if NOMIC not in modelos:
        print(f"⚠️ Falta {NOMIC}: esta lección es un duelo y necesita los dos modelos.")
        print(f"   Instálalo con: ollama pull {NOMIC}   y vuelve a correrla. (Se termina aquí sin error.)")
        sys.exit(0)
    print(f"✅ Ollama ({BGE} y {NOMIC}) y Qdrant están listos.")


comprobar_servicios()

# %% [markdown]
# ## 1. El conjunto de evaluación: 19 + 20 preguntas
#
# Con 19 preguntas, una sola vale 5 puntos de hit rate: muy poco para separar dos modelos buenos.
# Sumamos las 20 preguntas **reservadas** del nivel (`datos/evaluacion_reservada.json`, en la carpeta
# del nivel 5), con el mismo formato y una etiqueta de categoría (código, número, paráfrasis...).
#
# Reutilizamos `evaluar_buscador` **tal cual** de la solución del ejercicio 5.4 (si ya hiciste el tuyo,
# cambia la ruta por `ejercicios/ej_5_4_evaluar_buscador.py`).

# %%
spec = importlib.util.spec_from_file_location("ej54", DIR_NIVEL / "soluciones" / "ej_5_4_evaluar_buscador.py")
ej54 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ej54)
evaluar_buscador = ej54.evaluar_buscador

oficiales = [q for q in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"] if not q.get("fuera_de_dominio")]
reservadas = json.loads((DIR_NIVEL / "datos" / "evaluacion_reservada.json").read_text(encoding="utf-8"))["preguntas"]
dataset = oficiales + reservadas
print(f"Preguntas: {len(oficiales)} oficiales + {len(reservadas)} reservadas = {len(dataset)}")
print(f"Ahora una pregunta vale {1 / len(dataset):.3f} de hit rate (antes {1 / len(oficiales):.3f}).")

# %% [markdown]
# ## 2. Una colección, varios vectores por punto (*named vectors*)
#
# Hasta ahora cada punto de Qdrant tenía **un** vector. Qdrant permite guardar varios vectores con
# nombre en el mismo punto, cada uno con su propia dimensión. Así comparamos modelos sobre **los mismos
# trozos y el mismo payload**, sin duplicar colecciones:
#
# ```
# punto "menu.md::Bebidas de autor::0"
#   ├── vector "bge"          (1024 números)  ← bge-m3
#   ├── vector "nomic"        ( 768 números)  ← nomic-embed-text CON prefijo "search_document: "
#   ├── vector "nomic_crudo"  ( 768 números)  ← nomic-embed-text SIN prefijo (el error típico)
#   └── payload {fuente, seccion, texto}
# ```
#
# Al buscar, eliges con qué vector comparar: `query_points(..., using="nomic")`.

# %%
from comun.base_vectorial import _id_estable, cliente_qdrant

COLECCION = "n5_duelo"
trozos = trocear_documentos(cargar_documentos(), tamano=600, solapamiento=100)
textos = [t["texto"] for t in trozos]

tiempos_indexado = {}
embed("calentar", modelo=BGE)  # carga el modelo en memoria antes de cronometrar (la 1.ª carga tarda segundos)
inicio = time.perf_counter()
v_bge = embed(textos, modelo=BGE)
tiempos_indexado["bge"] = time.perf_counter() - inicio

embed("calentar", modelo=NOMIC)  # carga el modelo en memoria antes de cronometrar
inicio = time.perf_counter()
v_nomic = embed(["search_document: " + t for t in textos], modelo=NOMIC)
tiempos_indexado["nomic"] = time.perf_counter() - inicio
v_nomic_crudo = embed(textos, modelo=NOMIC)

qc = cliente_qdrant()
if qc.collection_exists(COLECCION):
    qc.delete_collection(COLECCION)
qc.create_collection(
    collection_name=COLECCION,
    vectors_config={
        "bge": VectorParams(size=v_bge.shape[1], distance=Distance.COSINE),
        "nomic": VectorParams(size=v_nomic.shape[1], distance=Distance.COSINE),
        "nomic_crudo": VectorParams(size=v_nomic_crudo.shape[1], distance=Distance.COSINE),
    },
)
qc.upsert(
    collection_name=COLECCION,
    points=[
        PointStruct(id=_id_estable(t), vector={"bge": a.tolist(), "nomic": b.tolist(), "nomic_crudo": c.tolist()}, payload=t)
        for t, a, b, c in zip(trozos, v_bge, v_nomic, v_nomic_crudo)
    ],
)
print(f"Colección '{COLECCION}': {qc.count(COLECCION).count} puntos, cada uno con 3 vectores con nombre.")
print(f"Dimensiones: bge = {v_bge.shape[1]}, nomic = {v_nomic.shape[1]}")
print(f"Tiempo de embeddings de los {len(trozos)} trozos (con el modelo ya cargado): "
      f"bge {tiempos_indexado['bge']:.2f} s · nomic {tiempos_indexado['nomic']:.2f} s")

# %% [markdown]
# ## 3. Cuatro buscadores para el duelo
#
# Cada buscador es una función `(pregunta, k) -> lista de trozos`, justo lo que pide `evaluar_buscador`.
# Guardamos en caché el embedding de cada pregunta para no recalcularlo (lo usaremos varias veces).
#
# | Buscador | Pregunta | Trozos |
# |---|---|---|
# | `bge` | tal cual | tal cual |
# | `nomic` (bien usado) | `search_query: ` + pregunta | `search_document: ` + trozo |
# | `nomic sin prefijos` | tal cual | tal cual |
# | `nomic mezclado` | tal cual | `search_document: ` + trozo |

# %%
cache_consultas: dict[tuple[str, str], list[float]] = {}


def vector_consulta(texto: str, modelo: str) -> list[float]:
    if (modelo, texto) not in cache_consultas:
        cache_consultas[(modelo, texto)] = embed(texto, modelo=modelo)[0].tolist()
    return cache_consultas[(modelo, texto)]


def hacer_buscador(modelo: str, nombre_vector: str, prefijo_consulta: str = ""):
    def buscar_con(pregunta: str, k: int) -> list[dict]:
        puntos = qc.query_points(collection_name=COLECCION, query=vector_consulta(prefijo_consulta + pregunta, modelo),
                                 using=nombre_vector, limit=k, with_payload=True).points
        return [{**p.payload, "score": p.score} for p in puntos]
    return buscar_con


buscadores = {
    "bge-m3 (1024)": hacer_buscador(BGE, "bge"),
    "nomic (768) con prefijos": hacer_buscador(NOMIC, "nomic", "search_query: "),
    "nomic sin prefijos": hacer_buscador(NOMIC, "nomic_crudo"),
    "nomic mezclado": hacer_buscador(NOMIC, "nomic"),
}

K = 5
resultados = {nombre: evaluar_buscador(f, dataset, k=K) for nombre, f in buscadores.items()}
print(f"{'buscador':<28}{'hit@5':>7}{'MRR':>7}{'prec@5':>8}   fallos")
for nombre, r in resultados.items():
    print(f"{nombre:<28}{r['hit_rate']:>7.2f}{r['mrr']:>7.2f}{r['precision']:>8.2f}   {r['fallos']}")

# %% [markdown]
# Lee la tabla con dos preguntas en mente:
# - **¿Ganó el de más dimensiones?** Compara `bge-m3 (1024)` con `nomic con prefijos (768)`.
# - **¿Cuánto cuesta olvidar los prefijos?** Compara las tres filas de `nomic`. Ninguna dio error:
#   Qdrant y Ollama aceptan felices un texto sin prefijo. Solo la métrica te avisa.
#
# Sé honesto con lo que ves: en nuestras preguntas en español el efecto de los prefijos es **pequeño y
# mixto** (con prefijos sube el MRR, pero el hit@5 puede bajar una o dos preguntas), y la peor fila suele
# ser la **mezclada** (trozos con prefijo, pregunta sin él), que es justo el error típico de producción:
# el script de indexado y la API de búsqueda los escribió gente distinta. La regla no es "los prefijos
# siempre suben X puntos", sino: **usa el modelo como dice su manual y comprueba con tu set**.
#
# Una pista de por qué: `bge-m3` se entrenó en más de 100 idiomas; `nomic-embed-text` se entrenó
# sobre todo con texto en **inglés**. Nuestras preguntas están en español chileno. La dimensión no
# compensa eso.

# %% [markdown]
# ## 4. ¿La diferencia es real? Pregunta por pregunta y con bootstrap
#
# Como en la lección 6, miramos la diferencia **pareada** (las mismas preguntas en A y en B) y la
# remuestreamos 1.000 veces (bootstrap) para obtener un intervalo de confianza del 95 %.
# Para tener el resultado por pregunta llamamos a `evaluar_buscador` con un dataset de **una** pregunta.

# %%
def por_pregunta(buscador, metrica: str) -> np.ndarray:
    return np.array([evaluar_buscador(buscador, [q], k=K)[metrica] for q in dataset])


def bootstrap_diferencia(a: np.ndarray, b: np.ndarray, repeticiones: int = 1000, semilla: int = 0):
    rng = np.random.default_rng(semilla)
    n = len(a)
    difs = np.array([(a[idx] - b[idx]).mean() for idx in (rng.integers(0, n, n) for _ in range(repeticiones))])
    return difs, np.percentile(difs, [2.5, 97.5])


rr_bge = por_pregunta(buscadores["bge-m3 (1024)"], "mrr")
rr_nomic = por_pregunta(buscadores["nomic (768) con prefijos"], "mrr")
hit_bge = por_pregunta(buscadores["bge-m3 (1024)"], "hit_rate")
hit_nomic = por_pregunta(buscadores["nomic (768) con prefijos"], "hit_rate")

difs_mrr, ic_mrr = bootstrap_diferencia(rr_bge, rr_nomic)
difs_hit, ic_hit = bootstrap_diferencia(hit_bge, hit_nomic)
print(f"Diferencia de MRR   (bge − nomic): {rr_bge.mean() - rr_nomic.mean():+.3f}   IC 95 % [{ic_mrr[0]:+.3f}, {ic_mrr[1]:+.3f}]")
print(f"Diferencia de hit@5 (bge − nomic): {hit_bge.mean() - hit_nomic.mean():+.3f}   IC 95 % [{ic_hit[0]:+.3f}, {ic_hit[1]:+.3f}]")
print(f"P(bge > nomic en MRR) según el bootstrap: {(difs_mrr > 0).mean():.2f}")
print("Si el intervalo NO cruza el 0, la diferencia es difícil de explicar por azar.")

rr_crudo = por_pregunta(buscadores["nomic sin prefijos"], "mrr")
hit_crudo = por_pregunta(buscadores["nomic sin prefijos"], "hit_rate")
_, ic_pref_mrr = bootstrap_diferencia(rr_nomic, rr_crudo)
_, ic_pref_hit = bootstrap_diferencia(hit_nomic, hit_crudo)
print()
print(f"Prefijos (con − sin), MRR:   {rr_nomic.mean() - rr_crudo.mean():+.3f}   IC 95 % [{ic_pref_mrr[0]:+.3f}, {ic_pref_mrr[1]:+.3f}]")
print(f"Prefijos (con − sin), hit@5: {hit_nomic.mean() - hit_crudo.mean():+.3f}   IC 95 % [{ic_pref_hit[0]:+.3f}, {ic_pref_hit[1]:+.3f}]")

print("\nPreguntas donde los modelos difieren (RR = 1/posición del primer relevante):")
for q, a, b in zip(dataset, rr_bge, rr_nomic):
    if abs(a - b) > 1e-9:
        print(f"   {q['id']:<4} bge {a:.2f} · nomic {b:.2f}   {q['pregunta']}")

# %% [markdown]
# Dos lecturas distintas del mismo bootstrap (en esta máquina): la ventaja de bge-m3 sobre nomic tiene un
# intervalo **lejos del 0** (≈ +0.18 a +0.42 de MRR): es real. El efecto de los prefijos en nomic tiene un
# intervalo que **cruza el 0**: con 39 preguntas no podemos afirmar que ayuden o que dañen en español.
# Que no se vea con 39 preguntas no significa que no exista: significa que hacen falta más datos.

# %% [markdown]
# ## 5. El costo: memoria, tiempo de indexado y latencia por consulta
#
# - **Memoria del vector** = dimensiones × 4 bytes (float32). Para 1 millón de trozos se multiplica.
# - **Indexado:** lo medimos arriba (embeddings de los 40 trozos con el modelo ya cargado).
# - **Latencia por consulta:** cuánto tarda en calcularse el embedding de una pregunta. Hacemos una de
#   calentamiento y medimos 15 preguntas nuevas (sin caché).
# - **Contexto máximo:** cuántos tokens acepta el modelo por texto (lo dice `ollama show`).

# %%
from comun.llm import cliente_ollama


def latencia_ms(modelo: str, prefijo: str = "") -> float:
    embed("calentamiento", modelo=modelo)
    tiempos = []
    for q in dataset[:15]:
        inicio = time.perf_counter()
        embed(prefijo + q["pregunta"] + " ?", modelo=modelo)  # el " ?" evita la caché de Ollama
        tiempos.append(time.perf_counter() - inicio)
    return float(np.median(tiempos) * 1000)


def contexto_maximo(modelo: str):
    info = cliente_ollama.show(modelo).modelinfo or {}
    return next((v for c, v in info.items() if c.endswith(".context_length")), None)


costo = {}
for nombre, modelo, dims, prefijo in [("bge-m3 (1024)", BGE, v_bge.shape[1], ""),
                                      ("nomic (768) con prefijos", NOMIC, v_nomic.shape[1], "search_query: ")]:
    costo[nombre] = {
        "dims": dims, "bytes": dims * 4, "gb_millon": dims * 4 * 1_000_000 / 1e9,
        "indexado_s": tiempos_indexado["bge" if modelo == BGE else "nomic"],
        "latencia_ms": latencia_ms(modelo, prefijo), "contexto": contexto_maximo(modelo),
    }
print(f"{'modelo':<26}{'dims':>6}{'bytes/vector':>14}{'GB por 1M trozos':>18}{'indexado 40 (s)':>17}{'ms/consulta':>13}{'contexto':>10}")
for nombre, c in costo.items():
    print(f"{nombre:<26}{c['dims']:>6}{c['bytes']:>14}{c['gb_millon']:>18.2f}{c['indexado_s']:>17.2f}{c['latencia_ms']:>13.1f}{c['contexto']!s:>10}")
print("\nOjo: los tiempos dependen de tu GPU y de qué otros modelos estén cargados; la memoria es exacta.")

# %% [markdown]
# ## 6. La ficha final (una página)
#
# Una decisión de ingeniería se comunica con una ficha corta: qué se comparó, con qué datos, qué salió en
# calidad (con su incertidumbre), qué cuesta, y la decisión. La guardamos en `salidas/n5_ficha_duelo.md`
# junto con un gráfico.

# %%
DIR_SALIDAS.mkdir(exist_ok=True)
nombres = ["bge-m3 (1024)", "nomic (768) con prefijos", "nomic sin prefijos"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(len(nombres))
ax1.bar(x - 0.2, [resultados[n]["hit_rate"] for n in nombres], width=0.4, label="hit@5")
ax1.bar(x + 0.2, [resultados[n]["mrr"] for n in nombres], width=0.4, label="MRR")
ax1.set_xticks(x, [n.replace(" (", "\n(") for n in nombres], fontsize=8)
ax1.set_ylim(0, 1.05)
ax1.set_title(f"Calidad ({len(dataset)} preguntas, k={K})")
ax1.legend()
modelos_costo = list(costo)
ax2.bar(modelos_costo, [costo[n]["gb_millon"] for n in modelos_costo], color=["tab:blue", "tab:orange"])
ax2.set_ylabel("GB de vectores por 1 millón de trozos")
ax2.set_title("Costo de memoria (float32)")
ax2.tick_params(axis="x", labelsize=8)
ruta_png = DIR_SALIDAS / "n5_duelo_modelos.png"
fig.savefig(ruta_png, dpi=120, bbox_inches="tight")
plt.show()

a, b = resultados["bge-m3 (1024)"], resultados["nomic (768) con prefijos"]
ganador = "bge-m3" if a["mrr"] - b["mrr"] > 0 and ic_mrr[0] > 0 else ("nomic-embed-text" if ic_mrr[1] < 0 else "empate técnico")
ficha = f"""# Ficha · Duelo de modelos de embeddings (Nébula Café)

**Pregunta:** ¿bge-m3 (1024 dims) o nomic-embed-text (768 dims) para el buscador?
**Datos:** {len(dataset)} preguntas ({len(oficiales)} oficiales + {len(reservadas)} reservadas), {len(trozos)} trozos (chunk 600), k = {K}.

## Calidad
| modelo | hit@5 | MRR | precision@5 | fallos |
|---|---|---|---|---|
""" + "\n".join(f"| {n} | {resultados[n]['hit_rate']:.2f} | {resultados[n]['mrr']:.2f} | {resultados[n]['precision']:.2f} | {', '.join(resultados[n]['fallos']) or '—'} |" for n in buscadores) + f"""

Diferencia de MRR bge − nomic: {a['mrr'] - b['mrr']:+.3f} (IC 95 % bootstrap [{ic_mrr[0]:+.3f}, {ic_mrr[1]:+.3f}]).

## Costo
| modelo | dims | bytes/vector | GB por 1M trozos | indexado 40 trozos | ms por consulta | contexto máx. |
|---|---|---|---|---|---|---|
""" + "\n".join(f"| {n} | {c['dims']} | {c['bytes']} | {c['gb_millon']:.2f} | {c['indexado_s']:.2f} s | {c['latencia_ms']:.1f} | {c['contexto']} |" for n, c in costo.items()) + f"""

## Decisión
- Resultado del duelo en MRR: **{ganador}**.
- Más dimensiones no es mejor por defecto: decide la calidad medida en TUS preguntas, y luego el costo.
- Si se usa nomic-embed-text, se usa como dice su manual: `search_query: ` / `search_document: `.
  Con prefijos: MRR {b['mrr']:.2f} / hit@5 {b['hit_rate']:.2f}; sin prefijos: MRR {resultados['nomic sin prefijos']['mrr']:.2f} / hit@5 {resultados['nomic sin prefijos']['hit_rate']:.2f};
  mezclado (trozos con prefijo, pregunta sin): MRR {resultados['nomic mezclado']['mrr']:.2f}. Ningún error avisa de la diferencia.

## Límites
- {len(dataset)} preguntas: una pregunta mueve {1 / len(dataset):.3f} el hit rate.
- Corpus pequeño (6 documentos); tiempos medidos en una sola máquina.
"""
ruta_md = DIR_SALIDAS / "n5_ficha_duelo.md"
ruta_md.write_text(ficha, encoding="utf-8")
print(ficha)
print("Ficha guardada en", ruta_md, "· gráfico en", ruta_png)

# %% [markdown]
# ## 🔎 Profundizar (opcional): ¿y si sumamos más modelos?
#
# Puedes saltarte esta celda. Si tienes `all-minilm` (384 dims) y `qwen3-embedding:4b` (2560 dims),
# los medimos igual para ver la relación entre dimensión y calidad. `qwen3-embedding` también usa una
# **instrucción** delante de la pregunta (como los prefijos de nomic). Tarda más: `qwen3-embedding:4b`
# es un modelo de 4 mil millones de parámetros.

# %%
instalados = {m.split(":")[0] for m in modelos_instalados()} | set(modelos_instalados())
extra = [("all-minilm", "all-minilm", "", ""),
         ("qwen3-embedding:4b", "qwen3-embedding:4b",
          "Instruct: Given a question, retrieve the document passages that answer it\nQuery: ", "")]
filas_dim = [(v_bge.shape[1], "bge-m3", resultados["bge-m3 (1024)"]),
             (v_nomic.shape[1], "nomic-embed-text", resultados["nomic (768) con prefijos"])]
for nombre, modelo, pre_q, pre_d in extra:
    if modelo not in instalados:
        print(f"(Se salta {nombre}: no está instalado.)")
        continue
    vectores = embed([pre_d + t for t in textos], modelo=modelo)
    matriz = vectores / np.linalg.norm(vectores, axis=1, keepdims=True)

    def buscar_en_memoria(pregunta: str, k: int, modelo=modelo, pre_q=pre_q, matriz=matriz) -> list[dict]:
        q = np.array(vector_consulta(pre_q + pregunta, modelo))
        orden = np.argsort(-(matriz @ (q / np.linalg.norm(q))))[:k]
        return [trozos[i] for i in orden]

    filas_dim.append((vectores.shape[1], nombre, evaluar_buscador(buscar_en_memoria, dataset, k=K)))

print(f"{'dims':>5}  {'modelo':<20}{'hit@5':>7}{'MRR':>7}")
for dims, nombre, r in sorted(filas_dim):
    print(f"{dims:>5}  {nombre:<20}{r['hit_rate']:>7.2f}{r['mrr']:>7.2f}")
print("\n¿La calidad sube siempre con la dimensión? Mira la columna MRR ordenada por dims.")

# %% [markdown]
# En esta máquina salió así (con 39 preguntas): all-minilm 384 → MRR ≈ 0.47; nomic 768 → ≈ 0.69;
# bge-m3 1024 → ≈ 0.99; qwen3-embedding 2560 → ≈ 0.95. El de **2560** dimensiones no le gana al de 1024,
# ocupa 2,5 veces más memoria por vector y tarda mucho más en indexar. La curva "más dimensiones = mejor"
# no existe: `all-minilm` queda último porque se entrenó en inglés, no por tener 384.
#
# Para la búsqueda en memoria usamos coseno con NumPy (como en el nivel 2) en vez de crear otra
# colección: con 40 trozos es instantáneo y el resultado es el mismo que daría Qdrant con búsqueda exacta.
# En la estación **comparar-modelos** del laboratorio (http://localhost:8000/#comparar-modelos) verás
# estos cuatro modelos lado a lado, con truncado de dimensiones, cuantización, memoria y velocidad.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Cambia `K = 5` por `K = 1`. ¿Se agranda la distancia entre modelos? (con k=1 solo cuenta el primero).
# 2. Usa el prefijo equivocado a propósito: `search_document: ` también en la consulta. ¿Cuánto baja?
# 3. Evalúa solo las preguntas reservadas de categoría `"codigo"` o `"numero"`. ¿Algún modelo sufre más?
# 4. Abre el panel de Qdrant (http://localhost:6333/dashboard) → `n5_duelo` → un punto: verás sus 3 vectores con nombre.
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué un modelo de 768 dimensiones puede ganarle a uno de 1024?
# 2. ¿Qué pasa si indexas con `search_document: ` pero consultas sin `search_query: `? ¿Da error?
# 3. ¿Qué tres números de costo pondrías en la ficha además de la calidad?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque la dimensión solo fija el tamaño del vector. La calidad depende del entrenamiento (idiomas,
#    datos, tarea). Un modelo bien entrenado para tu idioma y tu tipo de texto puede ganar con menos
#    dimensiones, y de paso ocupa menos memoria. Hay que medirlo con tus preguntas.
# 2. No da ningún error: los vectores tienen la misma dimensión y Qdrant los compara igual. Simplemente la
#    pregunta queda "en otra zona" del espacio y la calidad baja. Es un error silencioso: solo lo
#    detectas con el conjunto de evaluación.
# 3. Memoria (dims × 4 bytes × número de trozos), tiempo de indexado y latencia por consulta (y, si
#    aplica, el contexto máximo del modelo).
#
# </details>
