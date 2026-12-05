# %% [markdown]
# # 🔎 Extra opcional · Medir antes de elegir: numpy vs. Qdrant vs. FAISS vs. Chroma
#
# **Objetivo:** comparar herramientas con **los mismos datos, las mismas consultas y el mismo
# filtro**, en vez de fiarse de lo que dice cada página web. Medimos:
#
# - **construir**: segundos para cargar e indexar los vectores,
# - **latencia p95**: el tiempo de la consulta 95 de cada 100 (las lentas también importan),
# - **recall@10** frente a la búsqueda exacta,
# - si **filtra durante la búsqueda** por un campo del payload,
# - y qué pasa **al reiniciar** el programa.
#
# **Datos:** las 68 frases reales de los documentos de Nébula (embebidas con `bge-m3`) + 20.000
# vectores sintéticos de 1024 dimensiones con estructura (como en la lección 3).
#
# **Necesitas encendido:** Ollama y Qdrant. FAISS y Chroma son **opcionales**: este script **no
# instala nada**. Si quieres incluirlos, pide permiso a quien administra tu entorno y ejecuta
# `uv pip install faiss-cpu chromadb` (descarga unos cientos de MB). Si no están, se saltan.
#
# Ejecútalo con `uv run python niveles/nivel_3_bases_vectoriales/extras/medir_antes_de_elegir.py`.

# %%
import importlib.util
import re
import time
import urllib.request

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    CollectionStatus,
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    VectorParams,
)

from comun import embed
from comun.config import DIR_DOCUMENTOS, OLLAMA_URL, QDRANT_URL

for nombre, url in [("Ollama", f"{OLLAMA_URL}/api/version"), ("Qdrant", f"{QDRANT_URL}/readyz")]:
    try:
        urllib.request.urlopen(url, timeout=3)
    except Exception:
        raise SystemExit(f"No encuentro {nombre} ({url}). Enciéndelo y reintenta.")

# %% [markdown]
# ## 1. Mismo corpus, mismas consultas, mismo filtro

# %%
rng = np.random.default_rng(7)
frases, fuentes = [], []
for ruta in sorted(DIR_DOCUMENTOS.glob("*.md")):
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = re.sub(r"^[-*]\s+|\*\*", "", linea.strip())
        if len(linea) >= 25 and not linea.startswith(("#", "|")):
            frases.append(linea)
            fuentes.append(ruta.name)
reales = embed(frases)
D = reales.shape[1]

N_SINT = 20_000
receta = rng.standard_normal((8, D)).astype(np.float32)
sinteticos = rng.standard_normal((N_SINT, 8)).astype(np.float32) @ receta
sinteticos += 0.2 * float(np.sqrt(8)) * rng.standard_normal((N_SINT, D)).astype(np.float32)

X = np.vstack([reales, sinteticos]).astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
categorias = fuentes + ["sintetico"] * N_SINT
N = len(X)

preguntas = ["¿Cuánto cuesta el Café Aurora?", "La máquina muestra E-47", "¿Puedo llevar a mi perro?",
             "¿Cuántos días de vacaciones tengo?", "¿Hay descuento si llevo mi termo?"]
Q = np.vstack([embed(preguntas), X[rng.choice(N, 95, replace=False)] + 0.02 * rng.standard_normal((95, D)).astype(np.float32)])
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
FILTRO = "menu.md"  # "solo frases de la carta"
mascara = np.array([c == FILTRO for c in categorias])
miles = lambda x: f"{x:,}".replace(",", ".")
print(f"{miles(N)} vectores de {D} dims ({len(frases)} reales + {miles(N_SINT)} sintéticos); {len(Q)} consultas; "
      f"filtro categoria = '{FILTRO}' ({mascara.sum()} puntos).")
info_q = None  # se llena en la sección de Qdrant

verdad = [set(np.argsort(-(X @ q))[:10].tolist()) for q in Q]
verdad_filtro = [set(np.flatnonzero(mascara)[np.argsort(-(X[mascara] @ q))[:10]].tolist()) for q in Q]
resultados = []


def medir(nombre: str, buscar, buscar_filtrado, s_construir: float, filtra: str, reinicio: str):
    tiempos, aciertos, aciertos_f = [], 0, 0
    for q, v, vf in zip(Q, verdad, verdad_filtro):
        inicio = time.perf_counter()
        ids = buscar(q)
        tiempos.append((time.perf_counter() - inicio) * 1000)
        aciertos += len(v & set(ids))
        if buscar_filtrado is not None:
            aciertos_f += len(vf & set(buscar_filtrado(q)))
    resultados.append({
        "herramienta": nombre, "construir_s": s_construir, "p95_ms": float(np.percentile(tiempos, 95)),
        "recall": aciertos / (10 * len(Q)),
        "recall_filtro": aciertos_f / (10 * len(Q)) if buscar_filtrado is not None else None,
        "filtra": filtra, "reinicio": reinicio,
    })
    print(f"[listo] {nombre}")


# %% [markdown]
# ## 2. numpy (fuerza bruta): la referencia

# %%
inicio = time.perf_counter()
X_np = X.copy()
s = time.perf_counter() - inicio
medir("numpy (plano)",
      lambda q: np.argsort(-(X_np @ q))[:10].tolist(),
      lambda q: np.flatnonzero(mascara)[np.argsort(-(X_np[mascara] @ q))[:10]].tolist(),
      s, "a mano (máscara)", "se pierde (salvo np.save)")

# %% [markdown]
# ## 3. Qdrant (servidor, HNSW + índice de payload)

# %%
cliente = QdrantClient(url=QDRANT_URL, prefer_grpc=True)  # gRPC: más rápido para subir muchos vectores
COL = "n3_benchmark"
if cliente.collection_exists(COL):
    cliente.delete_collection(COL)
inicio = time.perf_counter()
cliente.create_collection(COL, vectors_config=VectorParams(size=D, distance=Distance.COSINE))
cliente.create_payload_index(COL, field_name="categoria", field_schema=PayloadSchemaType.KEYWORD)
cliente.upload_collection(COL, vectors=X, payload=[{"categoria": c} for c in categorias], ids=range(N),
                          batch_size=1000, wait=True)
while cliente.get_collection(COL).status != CollectionStatus.GREEN:
    time.sleep(0.5)
s = time.perf_counter() - inicio
info_q = cliente.get_collection(COL)
print(f"Qdrant: {miles(info_q.points_count)} puntos, {miles(info_q.indexed_vectors_count)} ya en grafos HNSW.")
filtro_q =Filter(must=[FieldCondition(key="categoria", match=MatchValue(value=FILTRO))])
medir("Qdrant (HNSW)",
      lambda q: [p.id for p in cliente.query_points(COL, query=q.tolist(), limit=10).points],
      lambda q: [p.id for p in cliente.query_points(COL, query=q.tolist(), limit=10, query_filter=filtro_q).points],
      s, "sí, durante la búsqueda", "se conserva (servidor + volumen)")
cliente.delete_collection(COL)

# %% [markdown]
# ## 4. FAISS (librería de Meta, en memoria) — solo si está instalada

# %%
if importlib.util.find_spec("faiss"):
    import faiss

    inicio = time.perf_counter()
    indice = faiss.IndexHNSWFlat(D, 32, faiss.METRIC_INNER_PRODUCT)  # producto punto = coseno (normalizados)
    indice.add(X)
    s = time.perf_counter() - inicio
    medir("FAISS (HNSW)", lambda q: indice.search(q[None, :], 10)[1][0].tolist(), None,
          s, "no de serie (filtrar después o por ids)", "se pierde (salvo faiss.write_index)")
else:
    print("(FAISS no está instalado: me lo salto.)")

# %% [markdown]
# ## 5. Chroma (base embebida, sin servidor) — solo si está instalada

# %%
if importlib.util.find_spec("chromadb"):
    import chromadb

    chroma = chromadb.EphemeralClient()
    inicio = time.perf_counter()
    col = chroma.create_collection("n3_benchmark", metadata={"hnsw:space": "cosine"})
    for i in range(0, N, 5000):  # Chroma limita el tamaño de cada lote
        col.add(ids=[str(j) for j in range(i, min(i + 5000, N))], embeddings=X[i : i + 5000].tolist(),
                metadatas=[{"categoria": c} for c in categorias[i : i + 5000]])
    s = time.perf_counter() - inicio
    medir("Chroma (HNSW)",
          lambda q: [int(x) for x in col.query(query_embeddings=[q.tolist()], n_results=10)["ids"][0]],
          lambda q: [int(x) for x in col.query(query_embeddings=[q.tolist()], n_results=10,
                                               where={"categoria": FILTRO})["ids"][0]],
          s, "sí (where)", "se pierde con EphemeralClient (PersistentClient guarda en disco)")
else:
    print("(Chroma no está instalado: me lo salto.)")

# %% [markdown]
# ## 6. La tabla

# %%
print(f"\n{'herramienta':16s} {'construir':>10s} {'p95':>9s} {'recall@10':>10s} {'con filtro':>11s}  {'¿filtra?':28s} al reiniciar")
for r in resultados:
    rf = f"{r['recall_filtro']:.2f}" if r["recall_filtro"] is not None else "—"
    print(f"{r['herramienta']:16s} {r['construir_s']:>8.1f} s {r['p95_ms']:>6.2f} ms {r['recall']:>10.2f} {rf:>11s}  "
          f"{r['filtra']:28s} {r['reinicio']}")

# %% [markdown]
# **Cómo leer la tabla:**
#
# - numpy es exacto (recall 1,00) y, con 20.000 vectores, rapidísimo: no necesitas más.
# - Qdrant paga el viaje por red en cada consulta (por eso su p95 puede ser **mayor** que el de
#   numpy con pocos datos), pero filtra durante la búsqueda, conserva los datos al reiniciar y lo
#   pueden usar varios programas a la vez.
# - FAISS y Chroma (si los instalaste) viven dentro de tu programa: sin viaje por red, pero lo que
#   no guardes explícitamente se pierde.
# - Repite con `N_SINT = 200_000` (si tu RAM lo permite) y mira cómo cambia el reparto: ahí la
#   fuerza bruta empieza a quedarse atrás.
