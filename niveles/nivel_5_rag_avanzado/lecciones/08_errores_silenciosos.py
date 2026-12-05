# %% [markdown]
# # Lección 8 · Errores silenciosos: fallos que no dan error
#
# **Objetivo:** aprender a **sospechar** de un RAG que "funciona". Los peores fallos no lanzan ninguna
# excepción: el código corre, Qdrant responde, el LLM contesta... pero la búsqueda es peor. Vas a
# **inyectar a propósito** cinco fallos reales, medir el hit@5 antes y después, y aprender cómo
# detectar cada uno sin esperar a que un usuario se queje.
#
# **Tiempo estimado:** 35 minutos.
#
# **Necesitas encendido:** Ollama (con `bge-m3`; `nomic-embed-text` es opcional) y Qdrant.
#
# ```
#  fallo inyectado ──► ¿excepción? NO ──► ¿el sistema responde? SÍ ──► ¿la métrica baja? ... a veces MUCHO
# ```
#
# La única defensa general es la que llevas todo el nivel construyendo: **un conjunto de evaluación y
# un número que vigilar**.

# %%
import importlib.util
import json
import sys
import uuid

import numpy as np
from qdrant_client.models import Distance, PointStruct, VectorParams

from comun import cargar_documentos, embed, modelos_instalados, trocear_documentos
from comun.config import ARCHIVO_EVALUACION, DIR_NIVELES

DIR_NIVEL = DIR_NIVELES / "nivel_5_rag_avanzado"


def comprobar_servicios() -> bool:
    """Devuelve True si además está nomic-embed-text (para el fallo de los prefijos)."""
    try:
        modelos = {m.split(":")[0] for m in modelos_instalados()}
    except Exception:
        print("❌ No puedo conectar con Ollama. Ábrelo (o ejecuta `ollama serve`) y vuelve a correr la lección.")
        sys.exit(1)
    if "bge-m3" not in modelos:
        print("❌ Falta bge-m3. Ejecuta: ollama pull bge-m3")
        sys.exit(1)
    try:
        from comun.base_vectorial import cliente_qdrant

        cliente_qdrant().get_collections()
    except Exception:
        print("❌ No puedo conectar con Qdrant. Desde la raíz del curso ejecuta: docker compose up -d")
        sys.exit(1)
    hay_nomic = "nomic-embed-text" in modelos
    print("✅ Ollama y Qdrant listos." + ("" if hay_nomic else " (Sin nomic-embed-text: se salta el fallo de los prefijos.)"))
    return hay_nomic


HAY_NOMIC = comprobar_servicios()

# %% [markdown]
# ## 1. La base sana
#
# Trozos de 600 caracteres, `bge-m3`, coseno, ids estables. Medimos con las 39 preguntas
# (19 oficiales + 20 reservadas) y la función `evaluar_buscador` del ejercicio 5.4.

# %%
from comun.base_vectorial import _id_estable, cliente_qdrant
from comun.llm import cliente_ollama

spec = importlib.util.spec_from_file_location("ej54", DIR_NIVEL / "soluciones" / "ej_5_4_evaluar_buscador.py")
ej54 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ej54)
evaluar_buscador = ej54.evaluar_buscador

evaluacion = json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
dataset = [q for q in evaluacion if not q.get("fuera_de_dominio")]
dataset += json.loads((DIR_NIVEL / "datos" / "evaluacion_reservada.json").read_text(encoding="utf-8"))["preguntas"]
trozos = trocear_documentos(cargar_documentos(), tamano=600, solapamiento=100)
textos = [t["texto"] for t in trozos]
qc = cliente_qdrant()
K = 5


def crear(coleccion: str, vectores, distancia=Distance.COSINE, ids=None, payloads=None):
    """Crea (o recrea) una colección y sube los vectores."""
    if qc.collection_exists(coleccion):
        qc.delete_collection(coleccion)
    qc.create_collection(coleccion, vectors_config=VectorParams(size=len(vectores[0]), distance=distancia))
    payloads = payloads or trozos
    ids = ids or [_id_estable(t) for t in payloads]
    qc.upsert(coleccion, points=[PointStruct(id=i, vector=list(map(float, v)), payload=p) for i, v, p in zip(ids, vectores, payloads)])


def buscador(coleccion: str, vectorizar):
    """Devuelve una función (pregunta, k) -> trozos que usa `vectorizar` para la pregunta."""
    def buscar_con(pregunta: str, k: int) -> list[dict]:
        puntos = qc.query_points(coleccion, query=list(map(float, vectorizar(pregunta))), limit=k, with_payload=True).points
        return [{**p.payload, "score": p.score} for p in puntos]
    return buscar_con


def vec_bge(texto: str):
    return embed(texto)[0]


v_bge = embed(textos)
crear("n5_err_sana", v_bge)
sana = evaluar_buscador(buscador("n5_err_sana", vec_bge), dataset, k=K)
print(f"Base sana: hit@5 = {sana['hit_rate']:.2f} · MRR = {sana['mrr']:.2f} · fallos = {sana['fallos']}")
tabla = []  # (fallo, hit antes, hit después, cómo detectarlo, nota)

# %% [markdown]
# ## 2. Fallo 1 · Prefijos olvidados
#
# `nomic-embed-text` espera `search_document: ` en los trozos y `search_query: ` en las preguntas.
# Error típico: el script de indexado los pone, pero alguien escribe la API de búsqueda sin el prefijo.

# %%
if HAY_NOMIC:
    v_nomic = embed(["search_document: " + t for t in textos], modelo="nomic-embed-text")
    crear("n5_err_nomic", v_nomic)
    bien = evaluar_buscador(buscador("n5_err_nomic", lambda q: embed("search_query: " + q, modelo="nomic-embed-text")[0]), dataset, k=K)
    mal = evaluar_buscador(buscador("n5_err_nomic", lambda q: embed(q, modelo="nomic-embed-text")[0]), dataset, k=K)
    print(f"nomic con prefijo en la pregunta: hit@5 {bien['hit_rate']:.2f} · MRR {bien['mrr']:.2f}")
    print(f"nomic SIN prefijo en la pregunta: hit@5 {mal['hit_rate']:.2f} · MRR {mal['mrr']:.2f}")
    tabla.append(("Prefijo olvidado en la consulta (nomic)", bien["hit_rate"], mal["hit_rate"],
                  "test que compare la consulta real con el manual del modelo; evaluar con el set", f"MRR {bien['mrr']:.2f} → {mal['mrr']:.2f}"))
else:
    print("(Se salta: falta nomic-embed-text.)")

# %% [markdown]
# ## 3. Fallo 2 · Producto punto (`Dot`) con vectores sin normalizar
#
# El endpoint nuevo de Ollama (`/api/embed`, el que usa `comun.embed`) devuelve vectores de **norma 1**.
# El antiguo (`/api/embeddings`) los devuelve **sin normalizar**. Si alguien copia un ejemplo viejo y
# además configura la colección con `Distance.DOT` "porque es más rápido", el producto punto premia a
# los vectores **largos**, no a los parecidos (lo viste en el nivel 2: coseno = punto ÷ normas).

# %%
def vec_viejo(texto: str) -> np.ndarray:
    return np.array(cliente_ollama.embeddings(model="bge-m3", prompt=texto).embedding)


v_viejo = np.array([vec_viejo(t) for t in textos])
normas = np.linalg.norm(v_viejo, axis=1)
print(f"Normas de los vectores del endpoint antiguo: mín {normas.min():.1f} · máx {normas.max():.1f} (deberían ser 1.0)")
crear("n5_err_dot", v_viejo, distancia=Distance.DOT)
dot = evaluar_buscador(buscador("n5_err_dot", vec_viejo), dataset, k=K)
print(f"Dot sin normalizar: hit@5 {dot['hit_rate']:.2f} · MRR {dot['mrr']:.2f} (sana: {sana['hit_rate']:.2f} · {sana['mrr']:.2f})")
tabla.append(("Dot con vectores sin normalizar", sana["hit_rate"], dot["hit_rate"],
              "revisar la distancia de la colección y que np.linalg.norm(v) ≈ 1", f"MRR {sana['mrr']:.2f} → {dot['mrr']:.2f}"))

# %% [markdown]
# ## 4. Fallo 3 · Ids aleatorios: re-indexar duplica todo
#
# En el nivel 3 usaste un id **estable** (`uuid5` del id del trozo) para que re-indexar **actualice**.
# Si usas `uuid4()` (aleatorio), cada vez que corres el script de indexado se **suman** copias. Nadie se
# entera: el top-5 se llena de trozos repetidos y deja fuera trozos distintos que también servían.

# %%
ids_1 = [str(uuid.uuid4()) for _ in trozos]
ids_2 = [str(uuid.uuid4()) for _ in trozos]  # "alguien corrió el script otra vez"
crear("n5_err_dup", list(v_bge) + list(v_bge), ids=ids_1 + ids_2, payloads=trozos + trozos)
dup = evaluar_buscador(buscador("n5_err_dup", vec_bge), dataset, k=K)
print(f"Puntos esperados: {len(trozos)} · puntos en la colección: {qc.count('n5_err_dup').count}")
ejemplo = buscador("n5_err_dup", vec_bge)("¿Cuánto cuesta el Café Aurora?", K)
print(f"Top-5 para el Café Aurora: {len({t['id'] for t in ejemplo})} trozos distintos de 5")
print(f"Duplicados: hit@5 {dup['hit_rate']:.2f} · MRR {dup['mrr']:.2f} · precision@5 {dup['precision']:.2f} "
      f"(sana: {sana['hit_rate']:.2f} · {sana['mrr']:.2f} · {sana['precision']:.2f})")
tabla.append(("Ids aleatorios + re-indexar (duplicados)", sana["hit_rate"], dup["hit_rate"],
              "count() vs n.º de trozos; ids repetidos en el top-k", "top-5 con ~2-3 trozos distintos; el hit casi no cambia: precision engañosa"))

# %% [markdown]
# ## 5. Fallo 4 · Umbral copiado de otro modelo
#
# En la lección 3 elegiste un umbral para `bge-m3` mirando sus scores. Si cambias de modelo y **copias**
# el umbral, puede quedar absurdo: cada modelo tiene su propia escala de coseno. Lo comprobamos con los
# scores top-1 de las 39 preguntas válidas y de 5 preguntas de fuera de dominio.

# %%
fuera = ["¿Cuál es la capital de Francia?", "¿Quién ganó el Mundial de fútbol de 2014?", "¿Cómo se cambia el aceite de un auto?",
         "Recomiéndame una película de terror", "¿Cuántos habitantes tiene Japón?"]


def top1(funcion, preguntas) -> list[float]:
    return [funcion(p, 1)[0]["score"] for p in preguntas]


UMBRAL_BGE = 0.40  # el de la lección 3
dentro_bge = top1(buscador("n5_err_sana", vec_bge), [q["pregunta"] for q in dataset])
fuera_bge = top1(buscador("n5_err_sana", vec_bge), fuera)
print(f"bge-m3 · válidas: mín {min(dentro_bge):.2f} · fuera: máx {max(fuera_bge):.2f} · umbral {UMBRAL_BGE}")


def con_umbral(funcion, umbral):
    """Si el mejor score no llega al umbral, el sistema responde 'no lo sé' (lista vacía)."""
    def buscar_con(pregunta, k):
        res = funcion(pregunta, k)
        return res if res and res[0]["score"] >= umbral else []
    return buscar_con


def calibrar(dentro: list[float], fuera_: list[float]) -> float:
    """Umbral (de 0.30 a 0.80) con menos errores: rechazos de válidas + fugas de las de fuera."""
    grilla = [u / 100 for u in range(30, 81)]
    return min(grilla, key=lambda u: sum(s < u for s in dentro) + sum(s >= u for s in fuera_))


if HAY_NOMIC:
    f_nomic = buscador("n5_err_nomic", lambda q: embed("search_query: " + q, modelo="nomic-embed-text")[0])
    dentro_nomic, fuera_nomic = top1(f_nomic, [q["pregunta"] for q in dataset]), top1(f_nomic, fuera)
    print(f"nomic  · válidas: mín {min(dentro_nomic):.2f} · fuera: máx {max(fuera_nomic):.2f}")
    umbral_nomic = calibrar(dentro_nomic, fuera_nomic)
    for nombre, u in [(f"recalibrado para nomic ({umbral_nomic:.2f})", umbral_nomic), (f"copiado de bge-m3 ({UMBRAL_BGE:.2f})", UMBRAL_BGE)]:
        r = evaluar_buscador(con_umbral(f_nomic, u), dataset, k=K)
        fugas = sum(s >= u for s in fuera_nomic)
        print(f"nomic con umbral {nombre:<28}: hit@5 {r['hit_rate']:.2f} · preguntas de fuera que se cuelan {fugas}/5")
        if u == umbral_nomic:
            hit_cal, fugas_cal = r["hit_rate"], fugas
        else:
            hit_cop, fugas_cop = r["hit_rate"], fugas
    tabla.append(("Umbral de bge-m3 copiado a nomic", hit_cal, hit_cop,
                  "recalibrar con scores dentro/fuera de CADA modelo", f"fugas {fugas_cal}/5 → {fugas_cop}/5"))
else:
    print("(Se salta la comparación con otro modelo: falta nomic-embed-text.)")

# %% [markdown]
# ## 6. Fallo 5 · `num_ctx` corto: el modelo lee solo el principio
#
# `num_ctx` es la ventana de contexto que Ollama le da al modelo (en tokens). Si un trozo es más largo,
# Ollama lo **recorta sin avisar** (por defecto `truncate=True`) y el embedding solo representa el
# principio. Pasa, por ejemplo, si alguien pone un `num_ctx` diminuto en un Modelfile "para ahorrar memoria".
# El campo `prompt_eval_count` de la respuesta delata cuántos tokens leyó de verdad.

# %%
def embed_ctx(lista: list[str], num_ctx: int):
    r = cliente_ollama.embed(model="bge-m3", input=lista, options={"num_ctx": num_ctx})
    return np.array(r.embeddings), r.prompt_eval_count


_, tokens_completos = embed_ctx(textos, 8192)
NUM_CTX_CORTO = 32
v_corto, tokens_cortos = embed_ctx(textos, NUM_CTX_CORTO)
print(f"Tokens leídos de los {len(textos)} trozos: con num_ctx=8192 → {tokens_completos} · con num_ctx={NUM_CTX_CORTO} → {tokens_cortos}")
crear("n5_err_ctx", v_corto)
ctx = evaluar_buscador(buscador("n5_err_ctx", vec_bge), dataset, k=K)
print(f"num_ctx={NUM_CTX_CORTO} al indexar: hit@5 {ctx['hit_rate']:.2f} · MRR {ctx['mrr']:.2f} · fallos {ctx['fallos']}")
try:
    cliente_ollama.embed(model="bge-m3", input=[textos[0]], options={"num_ctx": NUM_CTX_CORTO}, truncate=False)
except Exception as e:
    print(f"Con truncate=False Ollama SÍ protesta: {str(e)[:70]}...")
tabla.append((f"num_ctx={NUM_CTX_CORTO} al indexar (trozos recortados)", sana["hit_rate"], ctx["hit_rate"],
              "comparar prompt_eval_count con los tokens esperados; usar truncate=False", f"MRR {sana['mrr']:.2f} → {ctx['mrr']:.2f}"))

# %% [markdown]
# ## 7. La tabla de los errores silenciosos

# %%
print(f"{'fallo':<44}{'¿error?':>8}{'hit@5 antes':>12}{'después':>9}   cómo detectarlo · nota")
for fallo, a, d, detectar, nota in tabla:
    print(f"{fallo:<44}{'no':>8}{a:>12.2f}{d:>9.2f}   {detectar} · {nota}")

# %% [markdown]
# Lo que muestra la tabla (en esta máquina; tus cifras pueden variar un poco):
# - **Ninguno dio error.** Todos devolvieron 5 trozos con scores razonables.
# - El más dañino aquí es el `num_ctx` corto (MRR ≈ 0.99 → 0.79, 4 fallos nuevos): los trozos cuyo dato
#   está al final quedaron "ciegos".
# - El `Dot` sin normalizar casi no se nota **en este corpus** (MRR ≈ 0.99 → 0.97) porque las normas de
#   bge-m3 varían poco (≈ 25 a 27). No te confíes: con vectores de normas muy distintas (otro modelo,
#   vectores promediados, mezcla de fuentes) el trozo "más largo" gana aunque no se parezca.
# - Los duplicados **mejoran** la precision@5 (≈ 0.21 → 0.41): ¡una métrica que miente! El relevante cuenta
#   dos veces mientras el contexto pierde trozos distintos.
# - El umbral copiado no cambia el hit@5, pero con nomic un umbral de 0.40 equivale a **no tener umbral**:
#   todas las preguntas de fuera lo superan. (Y aquí ni recalibrado separa bien: nomic reparte los scores
#   de dentro y de fuera en la misma zona.)
# - Por eso se vigilan **varias** cifras, no solo una.
# - Cada fallo tiene una comprobación barata que se puede automatizar (un "test de humo" al arrancar):
#
# ```python
# assert abs(np.linalg.norm(vector) - 1) < 1e-3          # vectores normalizados
# assert qc.count(coleccion).count == len(trozos)         # sin duplicados
# assert respuesta.prompt_eval_count >= tokens_esperados  # el modelo leyó todo
# assert hit_rate_actual >= hit_rate_de_referencia - 0.05 # la calidad no cayó
# ```

# %%
for c in ["n5_err_sana", "n5_err_nomic", "n5_err_dot", "n5_err_dup", "n5_err_ctx"]:
    if qc.collection_exists(c):
        qc.delete_collection(c)
print("Colecciones de prueba borradas.")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Prueba `NUM_CTX_CORTO` = 64 y 128. ¿A partir de qué valor el hit@5 vuelve a la base sana? (Pista: mira los tokens por trozo.)
# 2. En el fallo 2, usa `Distance.COSINE` con los vectores viejos. ¿Se arregla? ¿Por qué?
# 3. Re-indexa 3 veces con `uuid4` en vez de 2. ¿Cuántos trozos distintos quedan en el top-5?
# 4. Inventa un sexto fallo: indexar con `bge-m3` y consultar con `nomic-embed-text` (otra dimensión). Ese sí da error: ¿cuál?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué los errores silenciosos son más peligrosos que los que lanzan una excepción?
# 2. ¿Qué comprobación detecta los duplicados sin mirar la calidad?
# 3. ¿Por qué no se puede copiar un umbral de score de un modelo a otro?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque el sistema sigue respondiendo y nadie se entera; la calidad cae y solo lo notas si mides
#    (o cuando un usuario se queja). Una excepción, en cambio, te obliga a arreglarlo de inmediato.
# 2. Comparar `qc.count(coleccion).count` con el número de trozos que indexaste, o buscar ids/textos
#    repetidos en el top-k.
# 3. Porque cada modelo reparte los cosenos en una escala distinta (uno pone las preguntas válidas en
#    0.45 y otro en 0.70). El umbral se calibra de nuevo con scores dentro y fuera de dominio del modelo nuevo.
#
# </details>
