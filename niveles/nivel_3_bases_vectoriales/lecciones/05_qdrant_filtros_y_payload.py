# %% [markdown]
# # Lección 5 · Qdrant: filtros, payload, actualizar y borrar
#
# **Objetivo:** usar el **payload** para filtrar búsquedas (por fuente, categoría y precio),
# recorrer puntos con `scroll`, contar, actualizar y borrar. Es lo que convierte una "bolsa de
# vectores" en una base de datos útil.
#
# **Tiempo estimado:** 50 minutos.
#
# **Necesitas encendido:** Ollama con `bge-m3` y Qdrant. Esta lección crea la colección `n3_nebula`.

# %%
import urllib.request

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    Range,
    VectorParams,
)

from comun import embed, modelos_instalados
from comun.config import MODELO_EMBEDDINGS, OLLAMA_URL, QDRANT_URL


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
        raise SystemExit(f"No encuentro Qdrant en {QDRANT_URL}. Ejecuta `docker compose up -d` en la carpeta del proyecto.")
    print("[OK] Ollama y Qdrant listos.")


comprobar_servicios()
cliente = QdrantClient(url=QDRANT_URL)
COLECCION = "n3_nebula"

# %% [markdown]
# ## 1. Fichas con un payload rico
#
# Esta vez guardamos fichas de **varios documentos** de Nébula Café. Cada una lleva en su payload:
#
# - `texto`: la frase (copiada tal cual del documento).
# - `fuente`: el archivo de donde viene.
# - `categoria`: `clientes`, `carta`, `maquina` o `equipo`.
# - `precio` (solo en la carta): un número, para poder filtrar por rango.

# %%
FICHAS = [
    # preguntas_frecuentes.md
    {"texto": "Se admiten perros y gatos con correa o transportín en la terraza y en el salón principal de todos los locales, excepto en el local de Barrio Italia, donde las mascotas solo pueden estar en la terraza.",
     "fuente": "preguntas_frecuentes.md", "categoria": "clientes"},
    {"texto": "El wifi es gratuito. La red se llama \"Nebula-Clientes\" y la clave viene impresa en el ticket de compra.",
     "fuente": "preguntas_frecuentes.md", "categoria": "clientes"},
    {"texto": "Por cada $1.000 de compra se acumula 1 órbita. Con 50 órbitas se canjea una bebida clásica gratis.",
     "fuente": "preguntas_frecuentes.md", "categoria": "clientes"},
    # menu.md
    {"texto": "Espresso: $1.800", "fuente": "menu.md", "categoria": "carta", "precio": 1800},
    {"texto": "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Es la bebida más vendida de la cadena. Precio: $3.900.",
     "fuente": "menu.md", "categoria": "carta", "precio": 3900},
    {"texto": "Eclipse: cold brew con agua tónica y piel de naranja, servido con hielo. Precio: $3.600.",
     "fuente": "menu.md", "categoria": "carta", "precio": 3600},
    {"texto": "Polvo de Estrellas: latte con cacao, canela y chispas doradas comestibles. Precio: $3.700.",
     "fuente": "menu.md", "categoria": "carta", "precio": 3700},
    {"texto": "Chocolate caliente de la casa: $2.800", "fuente": "menu.md", "categoria": "carta", "precio": 2800},
    {"texto": "Alfajor Lunar: alfajor de maicena con manjar y coco. $1.900.", "fuente": "menu.md", "categoria": "carta", "precio": 1900},
    {"texto": "Kuchen de murta: receta del sur de Chile, porción individual. $3.300.", "fuente": "menu.md", "categoria": "carta", "precio": 3300},
    # maquina_vesta_3000.md
    {"texto": "E-12: Temperatura de caldera baja. Espera 10 minutos sin usar la máquina; si el error persiste, revisa que el interruptor de la resistencia esté encendido.",
     "fuente": "maquina_vesta_3000.md", "categoria": "maquina"},
    {"texto": "E-21: Nivel de agua insuficiente. Revisa que la llave de paso esté abierta y que el filtro de agua no esté obstruido.",
     "fuente": "maquina_vesta_3000.md", "categoria": "maquina"},
    {"texto": "E-47: Fallo del caudalímetro del grupo 2. Puedes seguir trabajando solo con el grupo 1 y debes llamar al servicio técnico.",
     "fuente": "maquina_vesta_3000.md", "categoria": "maquina"},
    # politicas_empleados.md
    {"texto": "Cada persona tiene 15 días hábiles de vacaciones al año, más 1 día extra por cada 3 años de antigüedad.",
     "fuente": "politicas_empleados.md", "categoria": "equipo"},
    {"texto": "Los cambios de turno entre compañeros se solicitan en la app interna \"Constelación\" con al menos 48 horas de anticipación.",
     "fuente": "politicas_empleados.md", "categoria": "equipo"},
    {"texto": "Las propinas se reparten cada semana en partes iguales entre todo el equipo del local que trabajó esa semana, incluyendo cocina y limpieza.",
     "fuente": "politicas_empleados.md", "categoria": "equipo"},
]

if cliente.collection_exists(COLECCION):
    cliente.delete_collection(COLECCION)
vectores = embed([f["texto"] for f in FICHAS])
cliente.create_collection(COLECCION, vectors_config=VectorParams(size=vectores.shape[1], distance=Distance.COSINE))
cliente.upsert(
    COLECCION,
    points=[PointStruct(id=i, vector=v.tolist(), payload=f) for i, (f, v) in enumerate(zip(FICHAS, vectores))],
)
print(f"Colección '{COLECCION}' con {cliente.count(COLECCION).count} puntos.")

# %% [markdown]
# ## 1b. ¿Qué conviene guardar en el payload?
#
# El payload es para dos cosas: **mostrar** el resultado y **filtrar/auditar**. Una ficha de un
# proyecto real suele llevar algo así:
#
# | Campo | Para qué sirve |
# |---|---|
# | `texto` | Mostrarlo (y, en el nivel 4, dárselo al LLM) |
# | `fuente`, `seccion` | Filtrar ("solo el manual") y citar de dónde salió |
# | `posicion` | Ordenar los trozos de un mismo documento |
# | `hash` del texto | Saber si el texto cambió y hay que recalcular el embedding |
# | `modelo`, `dimension` | Detectar vectores hechos con otro modelo (¡no son comparables!) |
# | `fecha`, `version_troceado` | Auditar y reindexar solo lo viejo |
#
# Guardar el texto completo es cómodo, pero **engorda** la colección: cada punto carga su texto.
# Midamos cuánto pesa el payload con y sin `texto`:

# %%
import hashlib
import json

ejemplo = {
    **FICHAS[4],
    "seccion": "Bebidas de autor",
    "posicion": 0,
    "hash": hashlib.sha256(FICHAS[4]["texto"].encode()).hexdigest()[:16],
    "modelo": MODELO_EMBEDDINGS,
    "dimension": int(vectores.shape[1]),
    "fecha": "2026-11-26",
    "version_troceado": 1,
}
sin_texto = {k: v for k, v in ejemplo.items() if k != "texto"}
bytes_con = len(json.dumps(ejemplo, ensure_ascii=False).encode())
bytes_sin = len(json.dumps(sin_texto, ensure_ascii=False).encode())
print("Payload de ejemplo:", json.dumps(sin_texto, ensure_ascii=False))
print(f"Con texto: {bytes_con} bytes | sin texto: {bytes_sin} bytes | el vector: {vectores.shape[1] * 4} bytes")
print(f"Con 1.000.000 de trozos de ~2 KB de texto, solo los textos sumarían ~2 GB al payload.")

# %% [markdown]
# Y al **leer** no tienes por qué traer todo: `with_payload` acepta `True` (todo), `False` (nada) o
# una **lista de campos**. Traer menos = respuestas más livianas.

# %%
for opcion in [True, ["fuente"], False]:
    p = cliente.retrieve(COLECCION, ids=[4], with_payload=opcion)[0]
    print(f"with_payload={opcion!s:12s} -> {p.payload}")

# %% [markdown]
# ## 2. Índices de payload
#
# Con 16 puntos no hace falta, pero en una colección grande **conviene crear un índice** para
# cada campo por el que vas a filtrar (igual que un índice en una base de datos SQL).
#
# - **Sin índice**, para evaluar un filtro Qdrant tiene que **leer el payload de cada candidato**
#   y mirar el campo, uno por uno (como hacía tu MiniBase en Python).
# - **Con índice**, sabe al instante qué puntos cumplen. Además, el planificador de consultas lo
#   usa para decidir la estrategia: si el filtro deja **muy pocos** puntos, los compara todos por
#   fuerza bruta; si deja muchos, recorre el grafo HNSW saltándose los que no cumplen.
# - Conviene crearlos **antes de cargar los datos**: así se construyen junto con todo lo demás (y
#   Qdrant puede tenerlos en cuenta al armar el grafo HNSW).
#
# Hay que decir el tipo, y debe coincidir con el uso: `KEYWORD` para igualdad de textos (fuente,
# categoría), `INTEGER`/`FLOAT` para rangos de números (precio), `BOOL`, `DATETIME`, `TEXT` (para
# buscar palabras dentro de un texto)...
#
# ¿Y si te equivocas de tipo? Probemos un índice `KEYWORD` (de textos) sobre `precio` (que es un número):

# %%
cliente.create_payload_index(COLECCION, field_name="precio", field_schema=PayloadSchemaType.KEYWORD)
info_mal = cliente.get_collection(COLECCION).payload_schema["precio"]
print(f"Índice KEYWORD sobre 'precio': tipo={info_mal.data_type.value}, puntos indexados={info_mal.points}")
rango = Filter(must=[FieldCondition(key="precio", range=Range(lte=3000))])
print("El filtro de rango igual funciona (leyendo el payload, sin ayuda del índice):",
      cliente.count(COLECCION, count_filter=rango).count, "puntos")
try:
    cliente.scroll(COLECCION, order_by="precio", limit=3)
except Exception as e:
    print("Pero ordenar por precio falla:", str(e).split('"error":"')[-1][:70])
cliente.delete_payload_index(COLECCION, field_name="precio")

# %% [markdown]
# **Qué pasó:** el índice `KEYWORD` quedó **vacío** (0 puntos indexados), porque los precios son
# números y ese índice solo guarda textos. El filtro no se rompe, pero tampoco se acelera, y lo
# que necesita un índice numérico (como ordenar) falla. Lo borramos y creamos los correctos:

# %%
cliente.create_payload_index(COLECCION, field_name="fuente", field_schema=PayloadSchemaType.KEYWORD)
cliente.create_payload_index(COLECCION, field_name="categoria", field_schema=PayloadSchemaType.KEYWORD)
cliente.create_payload_index(COLECCION, field_name="precio", field_schema=PayloadSchemaType.INTEGER)
for campo, indice in cliente.get_collection(COLECCION).payload_schema.items():
    print(f"Índice de payload '{campo}': tipo={indice.data_type.value}, puntos indexados={indice.points}")

# %% [markdown]
# ## 3. Buscar con y sin filtro
#
# Un filtro se arma con `Filter`, que tiene tres "cajones" de condiciones:
#
# ```
# Filter(
#     must=[...],      # deben cumplirse TODAS      (Y lógico)
#     should=[...],    # debe cumplirse AL MENOS UNA (O lógico)
#     must_not=[...],  # no debe cumplirse NINGUNA   (NO lógico)
# )
# ```
#
# Cada condición es un `FieldCondition(key="campo", match=...)` o `FieldCondition(key="campo", range=...)`.

# %%
def buscar(consulta: str, k: int = 3, filtro: Filter | None = None, titulo: str = ""):
    puntos = cliente.query_points(
        COLECCION, query=embed(consulta)[0].tolist(), limit=k, query_filter=filtro, with_payload=True
    ).points
    print(f"\n{consulta}  {titulo}")
    for p in puntos:
        precio = f"  (${p.payload['precio']:,})".replace(",", ".") if "precio" in p.payload else ""
        print(f"   {p.score:.3f}  [{p.payload['categoria']}]  {p.payload['texto'][:75]}{precio}")
    if not puntos:
        print("   (ningún punto cumple el filtro)")
    return puntos


solo_maquina = Filter(must=[FieldCondition(key="fuente", match=MatchValue(value="maquina_vesta_3000.md"))])
buscar("No sale agua", titulo="-> sin filtro")
buscar("No sale agua", filtro=solo_maquina, titulo="-> solo maquina_vesta_3000.md")

# %% [markdown]
# Sin filtro, "No sale agua" puede traer fichas que hablan de agua en otro sentido. Si quien
# pregunta es un barista frente a la máquina, filtrar por la fuente de la máquina tiene todo el sentido.

# %% [markdown]
# ## 4. Filtro por rango numérico (precio)
#
# `Range(lt=..., lte=..., gt=..., gte=...)`: menor que, menor o igual, mayor que, mayor o igual.

# %%
carta_barata = Filter(must=[
    FieldCondition(key="categoria", match=MatchValue(value="carta")),
    FieldCondition(key="precio", range=Range(lte=3000)),
])
buscar("Algo dulce para acompañar el café", titulo="-> sin filtro")
buscar("Algo dulce para acompañar el café", filtro=carta_barata, titulo="-> carta y precio <= $3.000")

# %% [markdown]
# **Importante:** Qdrant filtra **mientras busca**, no después. Por eso pediste 3 y recibiste 3
# que cumplen (Espresso $1.800, Alfajor Lunar $1.900 y Chocolate caliente $2.800 son los únicos
# de la carta que cuestan $3.000 o menos). Si hubieras sacado el top-3 sin filtro y filtrado
# después en Python, podrías haberte quedado con menos.

# %% [markdown]
# ## 5. Más tipos de condiciones: `MatchAny` y `must_not`

# %%
clientes_o_equipo = Filter(must=[FieldCondition(key="categoria", match=MatchAny(any=["clientes", "equipo"]))])
buscar("¿Cómo funciona lo de los días libres?", filtro=clientes_o_equipo, titulo="-> categoría clientes O equipo")

sin_carta = Filter(must_not=[FieldCondition(key="categoria", match=MatchValue(value="carta"))])
buscar("Quiero algo gratis", k=3, filtro=sin_carta, titulo="-> todo MENOS la carta")

# %% [markdown]
# ## 6. Recorrer con `scroll` y contar con `count`
#
# `query_points` busca por **parecido**. A veces solo quieres **listar** los puntos que cumplen
# algo (por ejemplo, "dame todas las fichas del equipo"). Para eso está `scroll`: devuelve
# páginas de puntos y un `offset` para pedir la siguiente (o `None` si no hay más).

# %%
puntos, siguiente = cliente.scroll(
    COLECCION,
    scroll_filter=Filter(must=[FieldCondition(key="categoria", match=MatchValue(value="equipo"))]),
    limit=10,
    with_payload=True,
    with_vectors=False,
)
print(f"Fichas del equipo ({len(puntos)}), siguiente página: {siguiente}")
for p in puntos:
    print(f"   id={p.id}: {p.payload['texto'][:80]}")

# Recorrer TODA la colección página a página (de 5 en 5, para ver cómo funciona el offset)
todos, offset, paginas = [], None, 0
while True:
    pagina, offset = cliente.scroll(COLECCION, limit=5, offset=offset, with_payload=True)
    todos.extend(pagina)
    paginas += 1
    if offset is None:
        break
print(f"\nRecorrí {len(todos)} puntos en {paginas} páginas.")

filtro_carta = Filter(must=[FieldCondition(key="categoria", match=MatchValue(value="carta"))])
print("Puntos de la carta:", cliente.count(COLECCION, count_filter=filtro_carta).count)

# %% [markdown]
# ### 🔎 Profundizar (opcional): ordenar, contar rápido y por qué no paginar búsquedas
#
# - **`order_by`**: `scroll` puede devolver los puntos **ordenados por un campo** (por ejemplo, del
#   más caro al más barato). Necesita un índice numérico en ese campo (el `INTEGER` de `precio`).
# - **`count(exact=False)`**: cuenta **estimando** con los índices, sin revisar punto por punto.
#   En colecciones enormes es mucho más rápido; con pocos puntos da lo mismo.
# - **Paginar búsquedas con `offset`**: `query_points(..., limit=10, offset=1000)` funciona, pero
#   Qdrant tiene que encontrar los **offset + limit** = 1.010 mejores para devolverte los últimos
#   10. Cuanto más profunda la página, más cara. Para recorrer todo, usa `scroll`.

# %%
from qdrant_client.models import Direction, OrderBy

caros = cliente.scroll(COLECCION, order_by=OrderBy(key="precio", direction=Direction.DESC), limit=3)[0]
print("Los 3 más caros (order_by precio DESC):", [(p.payload["texto"].split(":")[0], p.payload["precio"]) for p in caros])
print("count exacto:", cliente.count(COLECCION, count_filter=filtro_carta, exact=True).count,
      "| count estimado (exact=False):", cliente.count(COLECCION, count_filter=filtro_carta, exact=False).count)
q = embed("café")[0].tolist()
pagina_1 = cliente.query_points(COLECCION, query=q, limit=3).points
pagina_2 = cliente.query_points(COLECCION, query=q, limit=3, offset=3).points
print("Página 1 de 'café':", [p.id for p in pagina_1], "| página 2 (offset=3):", [p.id for p in pagina_2],
      "-> para la página 2 Qdrant calculó los 6 mejores")

# %% [markdown]
# ## 7. Actualizar
#
# Hay dos maneras:
#
# - **Cambiar solo el payload** con `set_payload`: añade o cambia campos, sin tocar el vector.
#   Útil para metadatos como "destacado", "disponible", "fecha".
# - **Reemplazar el punto entero** con `upsert` y el mismo id: obligatorio si cambia el **texto**,
#   porque entonces cambia también el embedding.

# %%
# 7a. Marcar el Café Aurora (id=4) como destacado
cliente.set_payload(COLECCION, payload={"destacado": True}, points=[4])
destacados = cliente.scroll(
    COLECCION, scroll_filter=Filter(must=[FieldCondition(key="destacado", match=MatchValue(value=True))])
)[0]
print("Destacados:", [p.payload["texto"][:40] for p in destacados])

# 7b. Reemplazar la ficha del wifi (id=1) por una versión más completa (texto nuevo -> vector nuevo)
texto_nuevo = (
    "El wifi es gratuito. La red se llama \"Nebula-Clientes\" y la clave viene impresa en el ticket de compra. "
    "La clave cambia todos los lunes. Cada conexión dura un máximo de 2 horas."
)
cliente.upsert(COLECCION, points=[PointStruct(
    id=1,
    vector=embed(texto_nuevo)[0].tolist(),
    payload={"texto": texto_nuevo, "fuente": "preguntas_frecuentes.md", "categoria": "clientes"},
)])
print("Ficha 1 ahora dice:", cliente.retrieve(COLECCION, ids=[1])[0].payload["texto"][-60:])
print("Total de puntos (no cambió):", cliente.count(COLECCION).count)
buscar("¿Cuánto tiempo puedo estar conectado a internet?", k=1)

# %% [markdown]
# ### 7c. Cuidado: `upsert` reemplaza el punto **entero** (payload incluido)
#
# Un error típico: quieres actualizar solo el vector y haces `upsert` sin payload. Como `upsert`
# reemplaza el punto completo, el payload anterior **se pierde**. `set_payload`, en cambio,
# conserva lo que había y solo agrega o cambia los campos que le pasas.

# %%
antes = cliente.retrieve(COLECCION, ids=[5])[0].payload  # el Eclipse
print("ANTES:                    ", antes)
cliente.set_payload(COLECCION, payload={"disponible": True}, points=[5])
print("Tras set_payload:         ", cliente.retrieve(COLECCION, ids=[5])[0].payload)
cliente.upsert(COLECCION, points=[PointStruct(id=5, vector=vectores[5].tolist())])  # ¡sin payload!
print("Tras upsert SIN payload:  ", cliente.retrieve(COLECCION, ids=[5])[0].payload, " <- se borró todo")
cliente.upsert(COLECCION, points=[PointStruct(id=5, vector=vectores[5].tolist(), payload=antes)])  # lo reparamos
print("Reparado (upsert con el payload completo):", cliente.retrieve(COLECCION, ids=[5])[0].payload["texto"][:40], "...")

# %% [markdown]
# ## 8. Borrar
#
# - Por id: `delete(points_selector=PointIdsList(points=[...]))`.
# - Por filtro: `delete(points_selector=FilterSelector(filter=...))`. Muy útil para "borrar todo lo
#   que vino de este documento" cuando un archivo se actualiza o se elimina.

# %%
cliente.delete(COLECCION, points_selector=PointIdsList(points=[9]))  # el Kuchen de murta
print("Después de borrar el id 9:", cliente.count(COLECCION).count, "puntos")

cliente.delete(
    COLECCION,
    points_selector=FilterSelector(filter=Filter(must=[
        FieldCondition(key="fuente", match=MatchValue(value="politicas_empleados.md"))
    ])),
)
print("Después de borrar todo politicas_empleados.md:", cliente.count(COLECCION).count, "puntos")
buscar("¿Cuántos días de vacaciones tengo?", k=1, titulo="-> ya no existe la ficha correcta")

# %% [markdown]
# Mira el último resultado: la ficha de vacaciones ya no está, pero Qdrant **igual** devuelve el
# punto más parecido que queda, con un score más bajo. Una base vectorial siempre responde algo;
# decidir si ese algo sirve es trabajo tuyo (y del RAG del próximo nivel).

# %% [markdown]
# ## 9. Revisa el resultado en el dashboard
#
# Abre **http://localhost:6333/dashboard**, entra en `n3_nebula` y comprueba:
#
# - Que el punto 4 (Café Aurora) tiene `destacado: true` en su payload.
# - Que ya no hay puntos de `politicas_empleados.md` ni el id 9.
# - Que en la información de la colección aparecen los índices de payload.

# %%
print(f"Panel: {QDRANT_URL}/dashboard  ->  colección '{COLECCION}'")

# %% [markdown]
# ## Resumen
#
# | Quiero... | Uso |
# |---|---|
# | Buscar por parecido con condiciones | `query_points(..., query_filter=Filter(must=[...]))` |
# | Condición de igualdad / varias opciones | `MatchValue(value=...)` / `MatchAny(any=[...])` |
# | Condición numérica | `Range(gte=..., lte=...)` |
# | Excluir | `Filter(must_not=[...])` |
# | Listar sin buscar | `scroll(..., scroll_filter=..., limit=..., offset=...)` |
# | Contar | `count(..., count_filter=...)` |
# | Cambiar metadatos | `set_payload(..., payload={...}, points=[ids])` |
# | Cambiar el texto | `upsert` con el mismo id y el vector nuevo |
# | Borrar | `delete(..., points_selector=PointIdsList(...) o FilterSelector(...))` |
# | Filtrar rápido en colecciones grandes | `create_payload_index(..., field_schema=...)` (del tipo correcto, antes de cargar) |
# | Traer solo algunos campos | `with_payload=["fuente"]` (o `True` / `False`) |
# | Listar ordenado por un campo | `scroll(..., order_by=OrderBy(key="precio", direction=Direction.DESC))` |
#
# Recuerda: `upsert` reemplaza el punto entero (un upsert sin payload lo deja vacío); `set_payload`
# conserva lo que había.
#
# > `comun.base_vectorial.buscar(pregunta, k, coleccion, fuente)` ya hace una búsqueda con filtro
# > por `fuente` exactamente así. Lo usarás desde el nivel 4.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Busca "algo frío" con un filtro `precio` entre $3.000 y $3.700 (`Range(gte=3000, lte=3700)`).
# 2. Usa `should` con dos condiciones (categoría `maquina` o precio menor a $2.000) y mira qué devuelve.
# 3. Pide `k=10` con el filtro `carta_barata`: ¿cuántos puntos te devuelve Qdrant? ¿Por qué no 10?
# 4. Añade a todas las fichas de la carta un campo `"disponible": True` con `set_payload` usando un
#    filtro en vez de ids (pista: `set_payload(..., points=Filter(...))`) y luego márcate una como
#    no disponible.

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué diferencia hay entre `query_points` y `scroll`?
# 2. Cambias el texto de una ficha. ¿Basta con `set_payload`? ¿Por qué?
# 3. ¿Por qué es mejor filtrar dentro de `query_points` que filtrar después en Python?
#
# <details><summary>Ver respuestas</summary>
#
# 1. `query_points` ordena por parecido con un vector de consulta; `scroll` solo recorre (lista)
#    puntos, opcionalmente filtrados, sin ordenar por similitud.
# 2. No: el vector se calculó con el texto viejo. Hay que recalcular el embedding y hacer `upsert`
#    con el mismo id (o el buscador seguirá encontrando la ficha por su contenido antiguo).
# 3. Porque así Qdrant devuelve k resultados que cumplen el filtro. Si filtras después del top-k,
#    puedes quedarte con menos resultados (o ninguno), y además traes datos de más.
#
# </details>
