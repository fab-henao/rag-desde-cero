# %% [markdown]
# # Lección 4 · Qdrant: primeros pasos (colección, puntos y búsqueda)
#
# **Objetivo:** guardar las preguntas frecuentes de Nébula Café en una base de datos vectorial
# de verdad (Qdrant), buscar en ella y mirarla en su panel web.
#
# **Tiempo estimado:** 45 minutos el camino principal (más las celdas **🔎 Profundizar**, opcionales).
#
# **Necesitas encendido:** Ollama con `bge-m3` y Qdrant (`docker compose up -d` en la raíz del
# proyecto). Esta lección crea la colección `n3_faq` y la deja guardada para que la explores.

# %%
import json
import re
import time
import urllib.request
import uuid

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    CollectionStatus,
    Distance,
    HnswConfigDiff,
    OptimizersConfigDiff,
    PointStruct,
    QuantizationSearchParams,
    ScalarQuantization,
    ScalarQuantizationConfig,
    ScalarType,
    SearchParams,
    VectorParams,
    VectorParamsDiff,
)

from comun import embed, modelos_instalados
from comun.config import DIR_DOCUMENTOS, MODELO_EMBEDDINGS, OLLAMA_URL, QDRANT_URL


def comprobar_servicios():
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=3)
    except Exception:
        raise SystemExit(f"No encuentro Ollama en {OLLAMA_URL}. Ábrelo (o ejecuta `ollama serve`) y reintenta.")
    if not any(m.startswith(MODELO_EMBEDDINGS) for m in modelos_instalados()):
        raise SystemExit(f"Falta el modelo {MODELO_EMBEDDINGS}. Descárgalo con: ollama pull {MODELO_EMBEDDINGS}")
    try:
        urllib.request.urlopen(f"{QDRANT_URL}/readyz", timeout=3)
    except Exception:
        raise SystemExit(
            f"No encuentro Qdrant en {QDRANT_URL}. Abre Docker Desktop y ejecuta `docker compose up -d` "
            "en la carpeta del proyecto."
        )
    print(f"[OK] Ollama ({MODELO_EMBEDDINGS}) y Qdrant ({QDRANT_URL}) están listos.")


comprobar_servicios()

# %% [markdown]
# ## 1. Conectarse
#
# `QdrantClient` es el "control remoto" de Qdrant desde Python. Habla con el servidor que corre
# en Docker por HTTP. Todo lo que hagas queda guardado en el disco del contenedor: si cierras
# Python (o reinicias el computador), los datos siguen ahí.

# %%
cliente = QdrantClient(url=QDRANT_URL)
print("Colecciones que ya existen:", [c.name for c in cliente.get_collections().collections])

# %% [markdown]
# ### 🔎 Profundizar (opcional): ¿dónde viven los datos? WAL, volumen y `:memory:`
#
# Cuando haces un `upsert`, Qdrant primero lo anota en el **WAL** (*Write-Ahead Log*, registro de
# escritura anticipada): un diario donde apunta cada cambio **antes** de aplicarlo. Si el contenedor
# se apaga de golpe, al arrancar relee el diario y no pierde nada. Después pasa los datos a los
# **segmentos** (los archivos donde viven vectores, payload e índices). Todo está en la carpeta
# `/qdrant/storage` del contenedor, que en este curso es el **volumen** de Docker `qdrant_data`
# (mira `docker-compose.yml`).
#
# | Comando (en la carpeta del proyecto) | ¿Tus colecciones sobreviven? |
# |---|---|
# | `docker compose restart` | Sí |
# | `docker compose down` y luego `up -d` | Sí: el volumen no se borra |
# | `docker compose down -v` | **No**: `-v` borra los volúmenes (¡cuidado!) |
# | Apagar el computador | Sí |
#
# Para mirar la carpeta por dentro: `docker exec qdrant ls /qdrant/storage/collections`.
#
# Ojo con una trampa: `QdrantClient(":memory:")` (o `QdrantClient(path="carpeta")`) **no usa el
# servidor**. Es una versión local escrita en Python, dentro de tu programa, que busca por fuerza
# bruta y sirve para pruebas. Con `:memory:` todo desaparece al cerrar Python:

# %%
local = QdrantClient(":memory:")
local.create_collection("prueba", vectors_config=VectorParams(size=2, distance=Distance.COSINE))
local.upsert("prueba", points=[PointStruct(id=1, vector=[1.0, 0.0]), PointStruct(id=2, vector=[0.0, 1.0])])
print("Cliente ':memory:' -> puntos en 'prueba':", local.count("prueba").count)
otro_local = QdrantClient(":memory:")  # como si reiniciaras Python
print("Otro cliente ':memory:' -> colecciones:", [c.name for c in otro_local.get_collections().collections],
      "(vacío: no hay servidor ni disco)")
print("El servidor de Docker, en cambio, sigue teniendo:", len(cliente.get_collections().collections), "colecciones")

# %% [markdown]
# ## 2. Crear una colección
#
# Una **colección** es como una tabla: todos sus puntos tienen vectores del **mismo tamaño** y se
# comparan con la **misma métrica**. Hay que decidir ambas cosas al crearla:
#
# - `size`: las dimensiones del modelo. No lo escribimos a mano: lo sacamos de un embedding real.
# - `distance`: `Distance.COSINE`, la métrica natural para embeddings de texto.
#
# Usamos el nombre `n3_faq` (prefijo `n3_` = cosas de este nivel). Si ya existe de una ejecución
# anterior, la borramos para empezar de cero.

# %%
COLECCION = "n3_faq"
dimensiones = embed("hola").shape[1]
print("Dimensiones del modelo:", dimensiones)

if cliente.collection_exists(COLECCION):
    cliente.delete_collection(COLECCION)
cliente.create_collection(
    collection_name=COLECCION,
    vectors_config=VectorParams(size=dimensiones, distance=Distance.COSINE),
)
print(f"Colección '{COLECCION}' creada.")

# %% [markdown]
# ## 2b. La métrica se decide al crear (y Qdrant puede cambiar tu vector)
#
# Con `Distance.COSINE`, Qdrant **normaliza** cada vector al guardarlo (lo deja de largo 1), porque
# así el coseno se calcula como un simple producto punto. Con `Distance.DOT` lo guarda tal cual.
# Hagamos la prueba con el vector [3, 4] (largo 5) en dos colecciones de 2 dimensiones:

# %%
for nombre, metrica in [("n3_metrica_cos", Distance.COSINE), ("n3_metrica_dot", Distance.DOT)]:
    if cliente.collection_exists(nombre):
        cliente.delete_collection(nombre)
    cliente.create_collection(nombre, vectors_config=VectorParams(size=2, distance=metrica))
    cliente.upsert(nombre, points=[PointStruct(id=1, vector=[3.0, 4.0])])
    guardado = cliente.retrieve(nombre, ids=[1], with_vectors=True)[0].vector
    print(f"{metrica.value:7s}: envié [3, 4]  ->  Qdrant guardó {[round(x, 3) for x in guardado]}")
    cliente.delete_collection(nombre)

# %% [markdown]
# **Antes:** [3, 4]. **Después (COSINE):** [0,6, 0,8] = [3/5, 4/5], la misma dirección con largo 1.
# **Después (DOT):** [3, 4], sin tocar. Por eso con COSINE el vector que lees con `retrieve` no es
# exactamente el que enviaste (pero apunta igual, que es lo que importa para el coseno).
#
# La métrica, igual que `size`, **no se puede cambiar después**: si te equivocaste, hay que crear
# otra colección y volver a cargar los puntos. Elige la del modelo (coseno para `bge-m3` y `nomic`).

# %% [markdown]
# ## 3. Preparar los puntos
#
# Un **punto** tiene tres partes:
#
# ```
# PointStruct(
#     id=0,                         # entero sin signo o UUID (¡no vale un texto como "faq-0"!)
#     vector=[0.01, -0.03, ...],    # el embedding (1024 números)
#     payload={"pregunta": "...",   # datos extra en formato JSON: lo que quieras mostrar o filtrar
#              "respuesta": "...",
#              "fuente": "preguntas_frecuentes.md"},
# )
# ```

# %%
def cargar_faq() -> list[dict]:
    texto = (DIR_DOCUMENTOS / "preguntas_frecuentes.md").read_text(encoding="utf-8")
    fichas = []
    for bloque in texto.split("\n## ")[1:]:
        pregunta, _, respuesta = bloque.partition("\n")
        fichas.append({"pregunta": pregunta.strip(), "respuesta": respuesta.strip()})
    return fichas


fichas = cargar_faq()
textos = [f"{f['pregunta']}\n{f['respuesta']}" for f in fichas]
vectores = embed(textos)

puntos = [
    PointStruct(
        id=i,
        vector=vectores[i].tolist(),  # Qdrant espera una lista de floats, no un array de numpy
        payload={**fichas[i], "fuente": "preguntas_frecuentes.md"},
    )
    for i in range(len(fichas))
]
print(f"Preparé {len(puntos)} puntos. Ejemplo de payload:", puntos[1].payload)

# %% [markdown]
# ## 4. Insertar con `upsert`
#
# `upsert` = *update* + *insert*: si el id no existe, lo **inserta**; si ya existe, lo
# **reemplaza**. Por eso es seguro ejecutarlo dos veces: no se duplican los datos.

# %%
cliente.upsert(collection_name=COLECCION, points=puntos)
print("Puntos en la colección:", cliente.count(COLECCION).count)

cliente.upsert(collection_name=COLECCION, points=puntos)  # ¡otra vez!
print("Después de un segundo upsert con los mismos ids:", cliente.count(COLECCION).count, "(no se duplicaron)")

# %% [markdown]
# ## 4b. ¿Qué id usar? `uuid4` (al azar) vs. `uuid5` (sacado del contenido)
#
# Aquí usamos ids 0, 1, 2... porque las fichas tienen un orden fijo. En proyectos reales se usan
# mucho los **UUID** (identificadores de 128 bits como `9f1c...`). Hay dos sabores:
#
# - `uuid.uuid4()`: **al azar**. Cada vez que lo llamas sale uno distinto.
# - `uuid.uuid5(espacio, texto)`: **calculado a partir de un texto**. El mismo texto da siempre el
#   mismo id (es un *id estable*).
#
# Experimento: "reindexamos" la FAQ dos veces (como si corrieras tu script de carga dos veces).

# %%
COL_IDS = "n3_ids"
for sabor in ["uuid4", "uuid5"]:
    if cliente.collection_exists(COL_IDS):
        cliente.delete_collection(COL_IDS)
    cliente.create_collection(COL_IDS, vectors_config=VectorParams(size=dimensiones, distance=Distance.COSINE))
    for _ in range(2):  # cargamos DOS veces las mismas fichas
        cliente.upsert(COL_IDS, points=[
            PointStruct(
                id=str(uuid.uuid4() if sabor == "uuid4" else uuid.uuid5(uuid.NAMESPACE_URL, textos[i])),
                vector=vectores[i].tolist(),
                payload=fichas[i],
            )
            for i in range(len(fichas))
        ])
    top = cliente.query_points(COL_IDS, query=embed("¿Hay wifi?")[0].tolist(), limit=5).points
    print(f"{sabor}: {cliente.count(COL_IDS).count} puntos tras 2 cargas de {len(fichas)} fichas. Top-5 de '¿Hay wifi?':")
    for p in top:
        print(f"     {p.score:.3f}  {p.payload['pregunta']}   (id {str(p.id)[:8]}...)")
cliente.delete_collection(COL_IDS)

# %% [markdown]
# **Antes (uuid4):** 16 puntos y la misma ficha **repetida** en el top-5: cada carga creó ids nuevos.
# **Después (uuid5):** 8 puntos, sin repetidos: la segunda carga reemplazó a la primera.
# Por eso `comun.base_vectorial` calcula un id estable a partir del contenido de cada trozo.

# %% [markdown]
# ## 5. Mirar la colección por dentro

# %%
info = cliente.get_collection(COLECCION)
print("Estado:", info.status)
print("Puntos:", info.points_count)
print("Configuración de vectores:", info.config.params.vectors)

punto = cliente.retrieve(COLECCION, ids=[1], with_vectors=True)[0]
print(f"\nPunto id={punto.id}: payload={punto.payload['pregunta']!r}, vector de {len(punto.vector)} números")
print("Primeros 5 números del vector:", [round(x, 4) for x in punto.vector[:5]])

# %% [markdown]
# ### ¿Ya tiene índice HNSW? `indexed_vectors_count` vs. `points_count`

# %%
hnsw = info.config.hnsw_config
optim = info.config.optimizer_config
print(f"points_count          = {info.points_count}  (puntos guardados)")
print(f"indexed_vectors_count = {info.indexed_vectors_count}  (vectores que ya están en un grafo HNSW)")
print(f"segments_count        = {info.segments_count}  (Qdrant reparte los puntos en 'segmentos', cada uno con su propio índice)")
print(f"indexing_threshold    = {optim.indexing_threshold} KB  -> un segmento recién construye su grafo HNSW al superar este tamaño de vectores")
print(f"full_scan_threshold   = {hnsw.full_scan_threshold} KB  -> por debajo de esto, con filtros, Qdrant prefiere revisar todo (fuerza bruta)")
kb_por_vector = dimensiones * 4 / 1024
print(f"\nNuestros {info.points_count} vectores ocupan ~{info.points_count * kb_por_vector:.0f} KB. Harían falta unos "
      f"{int(optim.indexing_threshold / kb_por_vector):,} vectores de {dimensiones} dims en un mismo segmento para "
      "cruzar el umbral.".replace(",", "."))

# %% [markdown]
# **indexed_vectors_count = 0 está bien.** Con 8 puntos, construir un grafo sería un desperdicio:
# Qdrant busca por fuerza bruta (exacta) y responde en microsegundos. El grafo aparece solo cuando
# un segmento crece lo suficiente (lo verás en el 🔎 de la sección 7, con 20.000 vectores).

# %% [markdown]
# ## 6. Buscar con `query_points`
#
# Le das el vector de la consulta y `limit` (el k del top-k). Qdrant devuelve los puntos más
# parecidos con su `score`. Con métrica coseno: **más alto = más parecido**.

# %%
def buscar(consulta: str, k: int = 3):
    inicio = time.perf_counter()
    respuesta = cliente.query_points(
        collection_name=COLECCION,
        query=embed(consulta)[0].tolist(),
        limit=k,
        with_payload=True,
    )
    ms = (time.perf_counter() - inicio) * 1000
    print(f"\nConsulta: {consulta}   ({ms:.0f} ms incluyendo el embedding)")
    for p in respuesta.points:
        print(f"   id={p.id}  score={p.score:.3f}  {p.payload['pregunta']}")
    return respuesta.points


buscar("¿Puedo llevar a mi perro?")
buscar("¿Dónde encuentro la contraseña de internet?")
mejores = buscar("Quiero ver estrellas con telescopio", k=1)
print("\nRespuesta completa del mejor resultado:\n  ", mejores[0].payload["respuesta"])

# %% [markdown]
# Los resultados son los mismos que en tu buscador de la lección 1: Qdrant no es "más
# inteligente" (la inteligencia está en los embeddings). Lo que aporta es **guardar, escalar,
# filtrar y servir** esos vectores.

# %% [markdown]
# ## 7. ¿Búsqueda exacta o aproximada?
#
# Por defecto Qdrant usa su índice HNSW (aproximado). Pero con colecciones pequeñas ni siquiera
# lo construye: compara con todo, porque es más rápido que recorrer un grafo. Si quieres forzar la
# búsqueda exacta (por ejemplo, para medir el recall de la aproximada), usa `SearchParams(exact=True)`.

# %%
q = embed("¿Aceptan tarjeta de crédito?")[0].tolist()
aprox = cliente.query_points(COLECCION, query=q, limit=3).points
exacta = cliente.query_points(COLECCION, query=q, limit=3, search_params=SearchParams(exact=True)).points
print("Aproximada:", [p.id for p in aprox])
print("Exacta    :", [p.id for p in exacta])
print("¿Iguales?  ", [p.id for p in aprox] == [p.id for p in exacta], "(con 8 puntos, sí: Qdrant compara con todos)")

# %% [markdown]
# ### El mando de producción: `hnsw_ef`
#
# `hnsw_ef` es cuántos candidatos explora HNSW en **cada consulta** (la "lista de candidatos" de
# la capa 0). Se pasa en la búsqueda, así que puedes cambiarlo **en cada consulta, sin reconstruir
# nada**:
#
# ```python
# cliente.query_points(COLECCION, query=q, limit=3, search_params=SearchParams(hnsw_ef=128))
# ```
#
# - Más `hnsw_ef` = más recall y más lento. Menos = más rápido, pero se escapan vecinos.
# - Qdrant usa en realidad **max(hnsw_ef, limit)**: no tiene sentido explorar menos candidatos que
#   los k que pides.
# - Es el mando principal en producción: se sube si faltan resultados buenos y se baja si la
#   latencia importa más. Si no lo pasas, Qdrant usa `ef_construct` (100) como valor por defecto.
#
# En `n3_faq` no hay grafo (indexed_vectors_count = 0), así que `hnsw_ef` no cambia nada:

# %%
for ef in [1, 16, 128]:
    ids = [p.id for p in cliente.query_points(COLECCION, query=q, limit=3, search_params=SearchParams(hnsw_ef=ef)).points]
    print(f"hnsw_ef = {ef:3d} -> {ids}")

# %% [markdown]
# ### 🔎 Profundizar (opcional): un HNSW de verdad con 20.000 vectores
#
# Para ver los mandos de HNSW funcionando necesitamos una colección donde Qdrant **sí** construya
# el grafo. Creamos `n3_hnsw` con 20.000 vectores sintéticos de 256 dimensiones, agrupados en 200
# "temas" (como embeddings de textos parecidos). Los tres parámetros del grafo:
#
# | Parámetro | Dónde se fija | Qué controla | Valor por defecto |
# |---|---|---|---|
# | `m` | al crear (`hnsw_config`) | Vecinos por nodo. La capa 0 guarda **2·m**. Más m = más recall, grafo más grande (≈ N × 2·m × 4 bytes de enlaces) y construcción más lenta | 16 |
# | `ef_construct` | al crear (`hnsw_config`) | Candidatos que mira al **insertar** cada nodo. Más = grafo de mejor calidad y construcción más lenta. No cambia la memoria final ni el costo de buscar | 100 |
# | `hnsw_ef` | en **cada búsqueda** (`search_params`) | Candidatos que mira al **buscar**. Más = más recall y más latencia | = ef_construct |
#
# Pedimos `default_segment_number=1` para que los puntos queden en pocos segmentos grandes (cada
# segmento tiene su propio grafo y, si son muy chicos, Qdrant ni lo construye).

# %%
COL_HNSW = "n3_hnsw"
rng = np.random.default_rng(0)
N_SINT, D_SINT = 20_000, 256
centros = rng.standard_normal((200, D_SINT)).astype(np.float32)
sinteticos = centros[rng.integers(0, 200, N_SINT)] + rng.standard_normal((N_SINT, D_SINT)).astype(np.float32)
sinteticos /= np.linalg.norm(sinteticos, axis=1, keepdims=True)
consultas = sinteticos[rng.choice(N_SINT, 100, replace=False)] + 0.06 * rng.standard_normal((100, D_SINT)).astype(np.float32)
consultas /= np.linalg.norm(consultas, axis=1, keepdims=True)


def esperar_verde(nombre: str, limite_s: float = 180):
    """Espera a que la colección termine de construir sus índices (status green)."""
    inicio = time.perf_counter()
    time.sleep(0.5)
    while time.perf_counter() - inicio < limite_s:
        info = cliente.get_collection(nombre)
        if info.status == CollectionStatus.GREEN:
            print(f"   -> green tras {time.perf_counter() - inicio:.1f} s: indexed_vectors_count = "
                  f"{info.indexed_vectors_count:,} de {info.points_count:,}".replace(",", "."))
            return info
        time.sleep(0.5)
    raise SystemExit(f"La colección {nombre} no terminó de indexar en {limite_s} s. Revisa Docker.")


if cliente.collection_exists(COL_HNSW):
    cliente.delete_collection(COL_HNSW)
cliente.create_collection(
    COL_HNSW,
    vectors_config=VectorParams(size=D_SINT, distance=Distance.COSINE),
    hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
    optimizers_config=OptimizersConfigDiff(default_segment_number=1),
)
inicio = time.perf_counter()
cliente.upload_collection(COL_HNSW, vectors=sinteticos, ids=range(N_SINT), batch_size=2000, wait=True)
info = cliente.get_collection(COL_HNSW)
print(f"Subí {N_SINT:,} vectores en {time.perf_counter() - inicio:.1f} s. Estado: {info.status.value}, "
      f"indexed_vectors_count = {info.indexed_vectors_count:,}".replace(",", "."))
esperar_verde(COL_HNSW)

# La "verdad": los 10 vecinos exactos de cada consulta
verdad = [{p.id for p in cliente.query_points(COL_HNSW, query=c.tolist(), limit=10,
                                             search_params=SearchParams(exact=True)).points} for c in consultas]


def recall_y_ms(params: SearchParams) -> tuple[float, float]:
    aciertos, inicio = 0, time.perf_counter()
    for c, v in zip(consultas, verdad):
        puntos = cliente.query_points(COL_HNSW, query=c.tolist(), limit=10, search_params=params).points
        aciertos += len(v & {p.id for p in puntos})
    return aciertos / (10 * len(consultas)), (time.perf_counter() - inicio) * 1000 / len(consultas)


print("\nm = 16, mismo grafo, distinto hnsw_ef en cada búsqueda (limit = 10):")
for ef in [1, 10, 32, 128]:
    rec, ms = recall_y_ms(SearchParams(hnsw_ef=ef))
    print(f"   hnsw_ef = {ef:3d}: recall@10 = {rec:.2f}   ({ms:.1f} ms por consulta, casi todo es el viaje HTTP)")

# %% [markdown]
# **Qué observar:**
#
# - `hnsw_ef = 1` y `hnsw_ef = 10` dan **lo mismo**: Qdrant usa max(ef, limit) = 10.
# - Al subir `hnsw_ef` el recall sube hacia 1,00, **sin reconstruir nada**.
# - La latencia casi no cambia aquí: con 20.000 vectores manda el viaje por HTTP. Con millones de
#   vectores, explorar más candidatos sí se nota en milisegundos.
#
# Ahora cambiamos **m** a 4. Eso sí obliga a **reconstruir** el grafo: la colección pasa a
# `yellow` mientras lo rehace.

# %%
cliente.update_collection(COL_HNSW, hnsw_config=HnswConfigDiff(m=4))
print("Tras update_collection(m=4) el estado es:", cliente.get_collection(COL_HNSW).status.value, "(reconstruyendo)")
esperar_verde(COL_HNSW)
for ef in [10, 32, 128]:
    rec, _ = recall_y_ms(SearchParams(hnsw_ef=ef))
    print(f"   m = 4,  hnsw_ef = {ef:3d}: recall@10 = {rec:.2f}")
print(f"Enlaces de la capa 0 (aprox. N × 2·m × 4 bytes): m=16 -> {N_SINT * 2 * 16 * 4 / 1e6:.2f} MB | "
      f"m=4 -> {N_SINT * 2 * 4 * 4 / 1e6:.2f} MB")
cliente.update_collection(COL_HNSW, hnsw_config=HnswConfigDiff(m=16))  # volvemos a m = 16
esperar_verde(COL_HNSW)

# %% [markdown]
# Con **m = 4** cada nodo tiene pocos vecinos y la búsqueda se pierde más: con el mismo `hnsw_ef`
# el recall baja bastante. A cambio, el grafo ocupa menos y se construye más rápido.
#
# ### 🔎 Profundizar (opcional): comprimir los vectores en Qdrant (cuantización int8)
#
# La cuantización escalar guarda una copia de cada vector en **int8** (1 byte por número en vez de
# 4). Se activa **en caliente** con `update_collection` (sin crear otra colección). Opciones:
#
# - `quantile=0.99`: el rango de valores ignora el 1 % más extremo.
# - `always_ram=True`: la copia comprimida vive en RAM; los originales pueden ir a disco.
# - Al buscar: `rescore=True` reordena los candidatos con los vectores originales y
#   `oversampling=2` pide el doble de candidatos a la versión comprimida antes de reordenar.
#   Qdrant **conserva los originales** justamente para poder reordenar.

# %%
cliente.update_collection(
    COL_HNSW,
    quantization_config=ScalarQuantization(
        scalar=ScalarQuantizationConfig(type=ScalarType.INT8, quantile=0.99, always_ram=True)
    ),
)
esperar_verde(COL_HNSW)
print("Cuantización activa:", cliente.get_collection(COL_HNSW).config.quantization_config)
for nombre, cuant in [
    ("solo int8 (sin rescore)        ", QuantizationSearchParams(rescore=False)),
    ("int8 + rescore                 ", QuantizationSearchParams(rescore=True)),
    ("int8 + rescore + oversampling 2", QuantizationSearchParams(rescore=True, oversampling=2.0)),
]:
    rec, _ = recall_y_ms(SearchParams(hnsw_ef=128, quantization=cuant))
    print(f"   {nombre}: recall@10 = {rec:.2f}")
print(f"Memoria de los vectores: float32 = {N_SINT * D_SINT * 4 / 1e6:.1f} MB | copia int8 = {N_SINT * D_SINT / 1e6:.1f} MB")

# %% [markdown]
# **Qué observar:** sin rescore se pierde un poco de recall. Con `rescore=True` pero sin
# oversampling el recall **no sube**: solo se reordenan los mismos 10 candidatos. Con
# `oversampling=2` se reordenan 20 candidatos y se recupera casi todo.
#
# No confundas esto con la **cuantización de los pesos del modelo** (por ejemplo, `Q4_K_M` en
# `ollama show bge-m3`): esa achica el modelo para que quepa en la VRAM, pero sus vectores siguen
# saliendo en float32. Tampoco con `VectorParams(datatype=Datatype.FLOAT16)`, que guarda los
# vectores directamente en float16 y **no** conserva el original.
#
# ### Lo que se puede cambiar y lo que no
#
# `update_collection` acepta, para los vectores, solo estos campos:

# %%
print("Campos que se pueden cambiar en los vectores de una colección:", list(VectorParamsDiff.model_fields))
try:
    VectorParamsDiff(size=128)
except Exception as e:
    lineas = str(e).splitlines()
    print(f"Intento cambiar size -> error de validación: '{lineas[1].strip()}': {lineas[2].strip().split(' [')[0]}")
cliente.delete_collection(COL_HNSW)  # limpiamos los 20.000 vectores de prueba
print(f"(Borré '{COL_HNSW}' para no ocupar memoria.)")

# %% [markdown]
# **Mutable:** HNSW (`m`, `ef_construct`), cuantización, `on_disk` y optimizadores.
# **Inmutable:** `size` (las dimensiones) y la **métrica**. Para cambiarlas hay que crear una
# colección nueva y volver a cargar (y, si cambias de modelo, volver a calcular todos los embeddings).

# %% [markdown]
# ### 🔎 Profundizar (opcional): REST vs. gRPC
#
# Qdrant atiende de dos formas: **REST** en el puerto 6333 (mensajes JSON, texto legible: es lo
# que usa el dashboard y lo que viste en el laboratorio) y **gRPC** en el puerto 6334 (mensajes
# binarios **Protobuf**, más compactos y rápidos para mover muchos vectores). El cliente de Python
# usa REST salvo que le pidas `QdrantClient(url=..., prefer_grpc=True)`.

# %%
vector_real = vectores[0]
como_json = json.dumps(vector_real.tolist())
bytes_json = len(como_json.encode())
print(f"Un vector de {len(vector_real)} números: en JSON ocupa {bytes_json} bytes; en binario float32, "
      f"{vector_real.nbytes} bytes ({bytes_json / vector_real.nbytes:.1f} veces menos).")
try:
    cliente_grpc = QdrantClient(url=QDRANT_URL, prefer_grpc=True, timeout=5)
    for nombre_cliente, c in [("REST", cliente), ("gRPC", cliente_grpc)]:
        if c.collection_exists("n3_transporte"):
            c.delete_collection("n3_transporte")
        c.create_collection("n3_transporte", vectors_config=VectorParams(size=dimensiones, distance=Distance.COSINE))
        # 1.000 vectores: en JSON ya son ~23 MB (¡el límite de una petición REST de Qdrant es 32 MB!)
        lote = np.random.default_rng(1).standard_normal((1000, dimensiones)).astype(np.float32)
        inicio = time.perf_counter()
        c.upsert("n3_transporte", points=[PointStruct(id=i, vector=v.tolist()) for i, v in enumerate(lote)])
        print(f"   {nombre_cliente}: upsert de 1.000 vectores de {dimensiones} dims en {time.perf_counter() - inicio:.2f} s")
        c.delete_collection("n3_transporte")
except Exception as e:
    print("   (No pude probar gRPC en el puerto 6334:", type(e).__name__, ")")

# %% [markdown]
# **Qué observar:** el mismo vector pesa unas 5 veces más escrito como texto JSON que en binario.
# Por eso, para cargar millones de vectores, gRPC suele ir más rápido. Y por eso mismo una petición
# REST con demasiados vectores choca con el límite de 32 MB de Qdrant: hay que mandarlos en lotes
# (lo que hace `upload_collection` con `batch_size`).

# %% [markdown]
# ### 🔎 Profundizar (opcional): varios vectores por punto (named vectors)
#
# Una colección puede declarar **varios vectores con nombre**, cada uno con su tamaño y su métrica.
# Así un mismo punto (mismo id, mismo payload) guarda, por ejemplo, el embedding de `bge-m3`
# (1024) **y** el de `nomic-embed-text` (768). Al buscar eliges cuál usar con `using="bge"`.
# Sirve para comparar modelos sobre los mismos datos y para **migrar poco a poco** de un modelo a
# otro sin apagar el buscador.
#
# (`nomic-embed-text` pide prefijos: `search_document: ` para lo que guardas y `search_query: `
# para lo que preguntas.)

# %%
MODELO_2 = "nomic-embed-text"
if any(m.startswith(MODELO_2) for m in modelos_instalados()):
    COL_DUELO = "n3_duelo"
    v_nomic = embed([f"search_document: {t}" for t in textos], modelo=MODELO_2)
    if cliente.collection_exists(COL_DUELO):
        cliente.delete_collection(COL_DUELO)
    cliente.create_collection(COL_DUELO, vectors_config={
        "bge": VectorParams(size=vectores.shape[1], distance=Distance.COSINE),
        "nomic": VectorParams(size=v_nomic.shape[1], distance=Distance.COSINE),
    })
    cliente.upsert(COL_DUELO, points=[
        PointStruct(id=i, vector={"bge": vectores[i].tolist(), "nomic": v_nomic[i].tolist()}, payload=fichas[i])
        for i in range(len(fichas))
    ])
    print(f"'{COL_DUELO}': cada punto tiene un vector 'bge' de {vectores.shape[1]} y uno 'nomic' de {v_nomic.shape[1]}.")
    for consulta in ["¿Puedo llevar a mi perro?", "¿Dónde encuentro la contraseña de internet?", "Do you accept credit cards?"]:
        top_bge = cliente.query_points(COL_DUELO, query=embed(consulta)[0].tolist(), using="bge", limit=3).points
        top_nomic = cliente.query_points(COL_DUELO, query=embed(f"search_query: {consulta}", modelo=MODELO_2)[0].tolist(),
                                         using="nomic", limit=3).points
        print(f"\n{consulta}")
        print("   bge-m3: ", [p.payload["pregunta"][:28] for p in top_bge])
        print("   nomic:  ", [p.payload["pregunta"][:28] for p in top_nomic])
    try:  # un vector de 768 en el lugar del de 1024
        cliente.upsert(COL_DUELO, points=[PointStruct(id=0, vector={"bge": v_nomic[0].tolist()})])
    except Exception as e:
        detalle = re.search(r"expected dim: \d+, got \d+", str(e))
        print("\nMeter 768 números en 'bge' falla:", detalle.group(0) if detalle else str(e)[:120])
    print(f"\nMira '{COL_DUELO}' en el dashboard: cada punto muestra dos vectores de distinto largo.")
else:
    print(f"(No tienes {MODELO_2}: me salto esta celda opcional. Se instala con `ollama pull {MODELO_2}`.)")

# %% [markdown]
# **Qué observar:** los dos modelos coinciden en lo fácil y pueden discrepar en lo difícil (por
# ejemplo, preguntas en inglés sobre textos en español: `bge-m3` es multilingüe). Medir qué modelo
# es **mejor** de verdad requiere un set de evaluación: lo harás en el nivel 5.

# %% [markdown]
# ## 8. El panel web (dashboard)
#
# Abre en tu navegador: **http://localhost:6333/dashboard**
#
# 1. En **Collections** verás `n3_faq` con 8 puntos.
# 2. Entra en la colección: cada punto muestra su id y su payload (pregunta, respuesta, fuente).
# 3. Explora la pestaña de visualización (**Visualize**): dibuja tus vectores en 2D, como hiciste
#    con PCA en el nivel 2.
#
# La colección queda guardada: puedes volver a mirarla cuando quieras.

# %%
print(f"Abre {QDRANT_URL}/dashboard y busca la colección '{COLECCION}'.")

# %% [markdown]
# ## Resumen
#
# | Paso | Código |
# |---|---|
# | Conectar | `QdrantClient(url=QDRANT_URL)` |
# | Crear colección | `create_collection(nombre, vectors_config=VectorParams(size=d, distance=Distance.COSINE))` |
# | Insertar / reemplazar | `upsert(nombre, points=[PointStruct(id, vector, payload)])` |
# | Contar | `count(nombre).count` |
# | Leer por id | `retrieve(nombre, ids=[...])` |
# | Buscar | `query_points(nombre, query=vector, limit=k).points` |
# | Ajustar recall/velocidad por consulta | `search_params=SearchParams(hnsw_ef=128)` |
# | Ver si ya hay grafo HNSW | `get_collection(nombre).indexed_vectors_count` |
# | Cambiar HNSW / cuantización en caliente | `update_collection(nombre, hnsw_config=..., quantization_config=...)` |
#
# Ideas clave nuevas: con COSINE Qdrant normaliza lo que guardas; `size` y métrica no se cambian
# después; con ids `uuid5` (estables) reindexar no duplica; con `uuid4` sí.
#
# > En `comun.base_vectorial` tienes `crear_coleccion`, `indexar` y `buscar`, que hacen esto mismo.
# > Los usarás desde el nivel 4. En la próxima lección: **filtros, payload, actualizar y borrar**.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Crea una colección `n3_prueba_euclid` con `Distance.EUCLID`, inserta los mismos puntos y busca
#    "¿Puedo llevar a mi perro?". ¿El orden cambia? ¿Y los valores del score? (Con EUCLID, menor = mejor.)
# 2. Intenta insertar un punto con `id="faq-1"`. Lee el error: ¿qué tipos de id acepta Qdrant?
# 3. Crea una colección con `size=768` e intenta insertar los vectores de 1024. ¿Qué dice el error?
# 4. Cambia el payload de un punto y vuelve a hacer `upsert` con el mismo id. Míralo en el dashboard.

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué dos cosas fijas tiene una colección de Qdrant?
# 2. ¿Qué pasa si haces `upsert` de un punto con un id que ya existe?
# 3. ¿Qué parte de un punto usarías para guardar el texto original y la fuente?
#
# <details><summary>Ver respuestas</summary>
#
# 1. El tamaño de los vectores (dimensiones) y la métrica de distancia.
# 2. Se reemplaza el punto existente (vector y payload): no se duplica.
# 3. El payload.
#
# </details>
