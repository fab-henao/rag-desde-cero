# %% [markdown]
# # Lección 3 · Ingesta incremental con hash e ids estables
#
# **Objetivo:** indexar tus documentos de forma que re-indexar sea **rápido** (solo lo que cambió)
# y **seguro** (sin duplicados ni trozos huérfanos con datos viejos).
#
# **Tiempo estimado:** 45 minutos.
#
# **Necesitas encendido:** Ollama (`bge-m3`) y Qdrant. Esta lección no usa el LLM.
# Opcional: `nomic-embed-text` y `qwen3-embedding:4b` para ver qué pasa al mezclar modelos (si no están, esa parte se salta).
#
# Colección: `n6_incremental`. Trabajaremos con **copias** de algunos documentos en
# `salidas/n6_docs_demo/` para poder modificarlos sin tocar los originales.

# %%
import hashlib
import shutil
import time
import uuid

from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

from comun import (
    DIR_DOCUMENTOS,
    MODELO_EMBEDDINGS,
    buscar,
    cargar_documentos,
    cliente_qdrant,
    crear_coleccion,
    indexar,
    modelos_instalados,
    todos_los_trozos,
    trocear_markdown,
)
from comun.config import DIR_SALIDAS

COLECCION_LECCION = "n6_incremental"
CARPETA = DIR_SALIDAS / "n6_docs_demo"

try:
    if not any(m.startswith(MODELO_EMBEDDINGS) for m in modelos_instalados()):
        raise SystemExit(f"❌ Falta {MODELO_EMBEDDINGS}. Descárgalo con: ollama pull {MODELO_EMBEDDINGS}")
    cliente_qdrant().get_collections()
except SystemExit:
    raise
except Exception:
    raise SystemExit("❌ Necesito Ollama y Qdrant encendidos (abre Ollama y ejecuta `docker compose up -d`).")

# Empezamos de cero: carpeta con 3 documentos y colección vacía.
if CARPETA.exists():
    shutil.rmtree(CARPETA)
CARPETA.mkdir(parents=True)
for nombre in ("menu.md", "historia.md", "sostenibilidad.md"):
    shutil.copy(DIR_DOCUMENTOS / nombre, CARPETA / nombre)
crear_coleccion(COLECCION_LECCION, recrear=True)
print("Carpeta de prueba:", CARPETA)
print("Documentos:", sorted(p.name for p in CARPETA.iterdir()))

# %% [markdown]
# ## La huella digital: el hash
#
# Un **hash** (aquí SHA-256) convierte cualquier texto en 64 caracteres hexadecimales.
# Es como una huella digital:
#
# - El mismo texto **siempre** da el mismo hash.
# - Un cambio mínimo (una coma) da un hash **totalmente distinto**.
# - Es rapidísimo de calcular (mucho más que un embedding).


# %%
def hash_texto(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


print(hash_texto("Café Aurora: $3.900"))
print(hash_texto("Café Aurora: $3.900"), "← mismo texto, mismo hash")
print(hash_texto("Café Aurora: $3.90O"), "← cambié un 0 por una O")

t0 = time.perf_counter()
for doc in cargar_documentos():
    hash_texto(doc["texto"])
print(f"\nHash de los 6 documentos del corpus: {(time.perf_counter() - t0) * 1000:.2f} ms (¡casi nada!)")

# %% [markdown]
# ## Ids estables: el mismo trozo, el mismo id
#
# Qdrant identifica cada punto por su **id**. Si haces `upsert` con un id que ya existe,
# lo **reemplaza**; si el id es nuevo, **agrega** otro punto.
#
# - `uuid4()` → id aleatorio: cada indexación crea copias nuevas → **duplicados**.
# - `uuid5(espacio, "menu.md::Comida::0")` → id calculado a partir de un nombre:
#   siempre el mismo → re-indexar **sobrescribe**. Esto es lo que hace `comun` por dentro.

# %%
nombre_trozo = "menu.md::Comida::0"
print("uuid4 (aleatorio):", uuid.uuid4(), "|", uuid.uuid4())
print("uuid5 (estable):  ", uuid.uuid5(uuid.NAMESPACE_URL, nombre_trozo), "|",
      uuid.uuid5(uuid.NAMESPACE_URL, nombre_trozo))

# %% [markdown]
# ## La ingesta incremental, paso a paso
#
# ```
#  1. Leer qué hay en Qdrant: {fuente: hash_doc}   (guardamos el hash en el payload de cada trozo)
#  2. Para cada documento de la carpeta, calcular su hash y clasificar:
#       nuevo      → no estaba          → trocear + indexar
#       cambiado   → hash distinto      → BORRAR sus trozos viejos + trocear + indexar
#       sin cambio → hash igual         → nada
#  3. (Opcional) eliminados → estaban en Qdrant pero ya no en la carpeta → borrar
# ```


# %%
def hashes_guardados(coleccion: str) -> dict[str, str]:
    return {t["fuente"]: t.get("hash_doc", "") for t in todos_los_trozos(coleccion)}


def borrar_documento(fuente: str, coleccion: str) -> None:
    cliente_qdrant().delete(
        collection_name=coleccion,
        points_selector=FilterSelector(filter=Filter(must=[FieldCondition(key="fuente", match=MatchValue(value=fuente))])),
    )


def ingestar_incremental(carpeta, coleccion: str, borrar_viejos: bool = True, borrar_eliminados: bool = True) -> dict:
    t0 = time.perf_counter()
    guardados = hashes_guardados(coleccion)
    docs = cargar_documentos(carpeta)
    resumen = {"nuevos": [], "cambiados": [], "sin_cambios": [], "eliminados": [], "trozos_indexados": 0}
    por_indexar = []
    for doc in docs:
        h = hash_texto(doc["texto"])
        if doc["fuente"] not in guardados:
            resumen["nuevos"].append(doc["fuente"])
        elif guardados[doc["fuente"]] != h:
            resumen["cambiados"].append(doc["fuente"])
            if borrar_viejos:
                borrar_documento(doc["fuente"], coleccion)
        else:
            resumen["sin_cambios"].append(doc["fuente"])
            continue
        for trozo in trocear_markdown(doc):
            trozo["hash_doc"] = h  # ← el hash viaja en el payload
            por_indexar.append(trozo)
    if borrar_eliminados:
        en_carpeta = {d["fuente"] for d in docs}
        for fuente in guardados:
            if fuente not in en_carpeta:
                borrar_documento(fuente, coleccion)
                resumen["eliminados"].append(fuente)
    if por_indexar:
        resumen["trozos_indexados"] = indexar(por_indexar, coleccion)
    resumen["segundos"] = round(time.perf_counter() - t0, 2)
    return resumen


def total_puntos() -> int:
    return cliente_qdrant().count(COLECCION_LECCION).count


print("Ronda 1 (colección vacía):", ingestar_incremental(CARPETA, COLECCION_LECCION))
print("Puntos en Qdrant:", total_puntos())

# %% [markdown]
# ## Ronda 2: nada cambió
#
# Volvemos a ejecutar la ingesta sin tocar ningún archivo. Debería ser casi instantánea
# y no calcular ni un embedding.

# %%
print("Ronda 2 (sin cambios):", ingestar_incremental(CARPETA, COLECCION_LECCION))
print("Puntos en Qdrant:", total_puntos(), "← los mismos, sin duplicados")

# %% [markdown]
# ## Ronda 3: cambia un documento y llega uno nuevo
#
# Simulamos que sube el precio del Café Aurora y que agregamos las preguntas frecuentes.

# %%
menu = CARPETA / "menu.md"
menu.write_text(menu.read_text(encoding="utf-8").replace("Precio: $3.900", "Precio: $4.200"), encoding="utf-8")
shutil.copy(DIR_DOCUMENTOS / "preguntas_frecuentes.md", CARPETA / "preguntas_frecuentes.md")

print("Ronda 3:", ingestar_incremental(CARPETA, COLECCION_LECCION))
print("Puntos en Qdrant:", total_puntos())

top = buscar("¿Cuánto cuesta el Café Aurora?", k=1, coleccion=COLECCION_LECCION)[0]
print("\nTrozo más parecido a '¿Cuánto cuesta el Café Aurora?':")
print("  ¿dice $4.200?", "$4.200" in top["texto"], "· ¿dice $3.900?", "$3.900" in top["texto"])
viejos = [t for t in todos_los_trozos(COLECCION_LECCION) if "Precio: $3.900" in t["texto"]]
print("Trozos con el precio viejo que quedan en la colección:", len(viejos))

# %% [markdown]
# ## ⚠️ El problema de los trozos huérfanos
#
# ¿Por qué borramos los trozos viejos de un documento que cambió, si los ids son estables?
# Porque si el documento **se acorta**, ya no se generan algunos ids… y esos trozos viejos
# **se quedan** en Qdrant. Hagamos la prueba con `borrar_viejos=False`:
# dejamos `historia.md` solo con su primera sección.

# %%
historia = CARPETA / "historia.md"
original_historia = historia.read_text(encoding="utf-8")
corta = original_historia.split("## Expansión")[0]
historia.write_text(corta, encoding="utf-8")


def trozos_de(fuente: str) -> int:
    return sum(1 for t in todos_los_trozos(COLECCION_LECCION) if t["fuente"] == fuente)


esperados = len(trocear_markdown({"fuente": "historia.md", "texto": corta}))
ingestar_incremental(CARPETA, COLECCION_LECCION, borrar_viejos=False)
print(f"SIN borrar viejos → trozos de historia.md en Qdrant: {trozos_de('historia.md')} (deberían ser {esperados})")
print("   Esos trozos de más son huérfanos: ¡responderían con datos de la versión anterior!")

# Arreglamos: volvemos a cambiar el archivo (para que el hash cambie) y esta vez sí borramos.
historia.write_text(corta + "\n", encoding="utf-8")
ingestar_incremental(CARPETA, COLECCION_LECCION, borrar_viejos=True)
print(f"CON borrar viejos → trozos de historia.md en Qdrant: {trozos_de('historia.md')} (deberían ser {esperados})")

# %% [markdown]
# ## Ronda final: borrar un archivo de la carpeta
#
# Si eliminas un documento de tu carpeta, también deberías sacarlo de Qdrant
# (si no, la app seguiría respondiendo con él).

# %%
(CARPETA / "sostenibilidad.md").unlink()
print("Ronda final:", ingestar_incremental(CARPETA, COLECCION_LECCION))
fuentes = sorted({t["fuente"] for t in todos_los_trozos(COLECCION_LECCION)})
print("Documentos que quedan en Qdrant:", fuentes)
print("\n👉 Esta misma lógica (sin la parte de 'eliminados') está en app/logica.py → ingestar().")
print("   La app no borra 'eliminados' porque los archivos subidos desde el navegador no viven en una carpeta.")

# %% [markdown]
# ## Anota QUÉ modelo calculó los vectores (y niégate a mezclar)
#
# Los vectores de dos modelos distintos viven en "mapas" distintos: compararlos es como medir la distancia entre
# una calle de Santiago y una de Lima usando dos planos con escalas diferentes. Hay dos formas de mezclarlos:
#
# ```
#  1) DIMENSIÓN distinta (nomic 768 vs colección 1024)  → Qdrant da error   → te enteras (bien)
#  2) MISMA dimensión, otro modelo (o versión)           → Qdrant NO se queja → resultados basura en silencio (mal)
# ```
#
# Solución sencilla: al indexar, guarda en el **payload** de cada trozo la "huella" del modelo:
# `emb_modelo` (nombre con etiqueta), `emb_dim` (dimensiones) y `emb_digest` (el código que muestra
# `ollama list` en la columna ID). Antes de buscar, compara la huella del modelo de la consulta con la de la
# colección y **niégate a buscar** si no coinciden.
#
# ¿Por qué el digest? Porque el nombre `bge-m3:latest` puede apuntar a otro archivo si mañana haces
# `ollama pull bge-m3` y salió una versión nueva. El **digest** (un hash SHA-256 del archivo del modelo, como los
# hashes de esta lección) identifica el modelo **exacto**.

# %%
import json

import numpy as np
from qdrant_client.models import PointStruct

from comun import ARCHIVO_EVALUACION, embed
from comun.llm import cliente_ollama


def huella_modelo(modelo: str) -> dict:
    """Nombre completo, digest y dimensiones de un modelo de embeddings instalado en Ollama."""
    nombre = modelo if ":" in modelo else f"{modelo}:latest"
    for m in cliente_ollama.list().models:
        if m.model == nombre:
            return {"emb_modelo": nombre, "emb_digest": m.digest[:12], "emb_dim": int(embed("x", modelo=nombre).shape[1])}
    raise ValueError(f"El modelo {modelo} no está instalado (ollama pull {modelo})")


COLECCION_HUELLA = "n6_huella"
huella_bge = huella_modelo(MODELO_EMBEDDINGS)
print("Huella del modelo con que indexamos:", huella_bge)

trozos_huella = [t for d in cargar_documentos() for t in trocear_markdown(d)]
vectores_huella = embed([t["texto"] for t in trozos_huella])
qc_h = crear_coleccion(COLECCION_HUELLA, dimensiones=huella_bge["emb_dim"], recrear=True)
qc_h.upsert(COLECCION_HUELLA, points=[
    PointStruct(id=i, vector=v.tolist(), payload={**t, **huella_bge})  # ← la huella viaja con cada trozo
    for i, (t, v) in enumerate(zip(trozos_huella, vectores_huella))
])
print(f"Indexé {len(trozos_huella)} trozos en '{COLECCION_HUELLA}' con la huella en el payload.")


def mensaje_qdrant(e: Exception) -> str:
    """Extrae el mensaje legible de un error de Qdrant (viene dentro de la respuesta HTTP)."""
    import re

    m = re.search(r'"error":"([^"]+)"', str(e))
    return m.group(1) if m else str(e).splitlines()[0]


def huella_coleccion(coleccion: str) -> dict:
    puntos, _ = cliente_qdrant().scroll(coleccion, limit=1, with_payload=True)
    p = puntos[0].payload
    return {k: p.get(k) for k in ("emb_modelo", "emb_digest", "emb_dim")}


def buscar_verificado(pregunta: str, coleccion: str, modelo: str, k: int = 3) -> list[dict]:
    """Solo busca si el modelo de la consulta es EXACTAMENTE el que indexó la colección."""
    esperada, actual = huella_coleccion(coleccion), huella_modelo(modelo)
    if esperada != actual:
        raise ValueError(f"Me niego a buscar: la colección se indexó con {esperada} y la consulta usa {actual}. "
                         "Re-indexa con el modelo nuevo (o usa el mismo modelo).")
    v = embed(pregunta, modelo=modelo)[0]
    r = cliente_qdrant().query_points(coleccion, query=v.tolist(), limit=k, with_payload=True)
    return [{**p.payload, "score": p.score} for p in r.points]


pregunta_h = "¿Qué código de cliente doy al llamar al soporte técnico?"
print("\n✅ Mismo modelo:", [f"{t['fuente']} ({t['score']:.3f})" for t in buscar_verificado(pregunta_h, COLECCION_HUELLA, MODELO_EMBEDDINGS)])

instalados = {m.model for m in cliente_ollama.list().models}
if "nomic-embed-text:latest" in instalados:
    try:
        buscar_verificado(pregunta_h, COLECCION_HUELLA, "nomic-embed-text")
    except ValueError as e:
        print("\n🛑 Con nomic-embed-text (768 dims):", e)
    try:  # ¿y si no verificamos? Qdrant también falla, pero con un mensaje más críptico
        cliente_qdrant().query_points(COLECCION_HUELLA, query=embed(pregunta_h, modelo="nomic-embed-text")[0].tolist(), limit=3)
    except Exception as e:
        print("   Sin verificar, el error de Qdrant sería:", mensaje_qdrant(e))
else:
    print("\n(nomic-embed-text no está instalado: me salto la prueba de dimensión distinta)")

# %% [markdown]
# ### El caso peligroso: misma dimensión, otro modelo
#
# `qwen3-embedding:4b` produce 2560 dimensiones, pero se puede **recortar a 1024** (Ollama lo permite con
# `dimensions=1024`). Entonces encaja en la colección de `bge-m3`… y Qdrant acepta la búsqueda sin chistar.
# Medimos hit@3 con 8 preguntas del set de evaluación: con el modelo correcto y con el "impostor".

# %%
evaluacion_h = [p for p in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
                if p.get("debe_contener")][:8]


def hit3_con_vectores(vectores_preg) -> int:
    aciertos = 0
    for p, v in zip(evaluacion_h, vectores_preg):
        r = cliente_qdrant().query_points(COLECCION_HUELLA, query=v.tolist(), limit=3, with_payload=True)
        aciertos += any(p["debe_contener"].lower() in x.payload["texto"].lower() for x in r.points)
    return aciertos


preguntas_h = [p["pregunta"] for p in evaluacion_h]
print(f"bge-m3 (el modelo correcto):           hit@3 = {hit3_con_vectores(embed(preguntas_h))} de {len(evaluacion_h)}")
if "qwen3-embedding:4b" in instalados:
    impostor = cliente_ollama.embed(model="qwen3-embedding:4b", input=preguntas_h, dimensions=1024).embeddings
    print(f"qwen3-embedding recortado a 1024 dims:  hit@3 = {hit3_con_vectores(np.array(impostor))} de {len(evaluacion_h)}"
          "  ← Qdrant no dio ningún error")
    try:
        buscar_verificado(preguntas_h[0], COLECCION_HUELLA, "qwen3-embedding:4b")
    except ValueError as e:
        print("🛑 buscar_verificado lo detecta:", str(e)[:150], "...")
else:
    print("(qwen3-embedding:4b no está instalado: me salto la prueba del impostor)")
print("\n👉 Moraleja: la dimensión te protege solo a veces. La huella (modelo + digest + dimensión) siempre.")

# %% [markdown]
# ## 🔎 Profundizar (opcional): una caché de embeddings
#
# *Puedes saltarte esta sección: el camino principal ya terminó.*
#
# La ingesta incremental evita recalcular documentos **enteros** que no cambiaron. Una **caché de embeddings**
# va más fino: guarda cada vector con una **clave** y, si vuelve a aparecer el mismo texto (aunque esté en otro
# documento o en otra colección), lo reutiliza.
#
# La clave tiene que decir **todo lo que cambia el vector**:
#
# ```
#  clave = sha256(texto) + modelo + digest      ← correcto
#  clave = sha256(texto)                        ← peligroso: ¿qué modelo lo calculó?
# ```

# %%
cache: dict[str, list[float]] = {}


def clave_cache(texto: str, huella: dict) -> str:
    return f"{hash_texto(texto)}|{huella['emb_modelo']}|{huella['emb_digest']}"


def embed_con_cache(textos: list[str], modelo: str, huella: dict, usar_modelo_en_clave: bool = True):
    clave = (lambda t: clave_cache(t, huella)) if usar_modelo_en_clave else hash_texto
    faltan = [t for t in dict.fromkeys(textos) if clave(t) not in cache]
    if faltan:
        for t, v in zip(faltan, embed(faltan, modelo=modelo)):
            cache[clave(t)] = v.tolist()
    return [cache[clave(t)] for t in textos], len(faltan)


textos_cache = [t["texto"] for t in trozos_huella]
t0 = time.perf_counter()
_, calculados = embed_con_cache(textos_cache, MODELO_EMBEDDINGS, huella_bge)
t_sin = time.perf_counter() - t0
t0 = time.perf_counter()
_, calculados2 = embed_con_cache(textos_cache, MODELO_EMBEDDINGS, huella_bge)
t_con = time.perf_counter() - t0
print(f"1ª vez (caché vacía): {t_sin * 1000:8.1f} ms · embeddings calculados: {calculados}")
print(f"2ª vez (caché llena): {t_con * 1000:8.1f} ms · embeddings calculados: {calculados2}"
      f"  → {t_sin / max(t_con, 1e-6):,.0f} veces más rápido")

# %% [markdown]
# ### El error de una caché sin el modelo en la clave
#
# Imagina que ayer probaste `nomic-embed-text` (768 dims) y la caché guardó sus vectores con clave = solo
# `sha256(texto)`. Hoy indexas con `bge-m3` en una colección de 1024: la caché "acierta" (mismo texto)
# y te devuelve el vector viejo de 768…

# %%
if "nomic-embed-text:latest" in instalados:
    cache.clear()
    huella_nomic = huella_modelo("nomic-embed-text")
    embed_con_cache(textos_cache[:3], "nomic-embed-text", huella_nomic, usar_modelo_en_clave=False)  # "ayer"
    vectores_hoy, calculados = embed_con_cache(textos_cache[:3], MODELO_EMBEDDINGS, huella_bge, usar_modelo_en_clave=False)
    print(f"Caché sin modelo en la clave: calculados hoy = {calculados} (¡reutilizó los de ayer!), "
          f"dimensión del vector = {len(vectores_hoy[0])}")
    try:
        cliente_qdrant().upsert(COLECCION_HUELLA, points=[PointStruct(id=9999, vector=vectores_hoy[0], payload={})])
    except Exception as e:
        print("🛑 Qdrant lo rechaza:", mensaje_qdrant(e))
    vectores_bien, calculados = embed_con_cache(textos_cache[:3], MODELO_EMBEDDINGS, huella_bge)
    print(f"Caché con modelo + digest en la clave: calculados = {calculados}, dimensión = {len(vectores_bien[0])} ✅")
    print("👉 Y si los dos modelos tuvieran la misma dimensión, Qdrant NO lo habría rechazado: basura silenciosa.")
else:
    print("(nomic-embed-text no está instalado: me salto esta demostración)")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Cambia solo una coma de `menu.md` en la carpeta de prueba y vuelve a ingestar: ¿se re-indexa? ¿Debería?
# 2. Copia un documento con **otro nombre** (`menu_copia.md`). ¿Lo detecta como nuevo aunque el contenido sea idéntico? ¿Cómo lo evitarías?
# 3. Mide `segundos` de la ronda 1 vs la ronda 2. ¿Cuántas veces más rápida es la ingesta sin cambios?
# 4. Cambia `uuid5` por `uuid4` en tu cabeza: ¿cuántos puntos tendría Qdrant después de las rondas 1 y 2?
# 5. En `buscar_verificado`, cambia a mano el `emb_digest` guardado (simula que hiciste `ollama pull bge-m3` y cambió la versión). ¿Se niega a buscar aunque el nombre y la dimensión sean iguales?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué dos problemas resuelven juntos el hash y los ids estables?
# 2. Si un documento cambia, ¿por qué no basta con hacer upsert de sus trozos nuevos?
# 3. ¿Dónde guardamos el hash de cada documento y qué ventaja tiene?
#
# <details><summary>Respuestas</summary>
#
# 1. El hash evita recalcular embeddings de documentos que no cambiaron (velocidad); los ids estables evitan duplicados al re-indexar (upsert sobrescribe).
# 2. Porque si el documento ahora tiene menos trozos, los trozos viejos que sobran no se sobrescriben y quedan huérfanos con información antigua. Hay que borrar por `fuente` primero.
# 3. En el payload de cada trozo (`hash_doc`) dentro de Qdrant. El estado vive junto a los datos: no hay un archivo aparte que se pueda desincronizar.
#
# </details>
