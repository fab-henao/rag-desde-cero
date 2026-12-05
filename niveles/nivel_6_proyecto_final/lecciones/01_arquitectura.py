# %% [markdown]
# # Lección 1 · Arquitectura de una app RAG: ingesta offline vs consulta online
#
# **Objetivo:** ver tu RAG como una *aplicación* con dos partes bien separadas
# y medir cuánto tarda cada pieza, para saber dónde vale la pena optimizar.
#
# **Tiempo estimado:** 35 minutos.
#
# **Necesitas encendido:** Ollama (con `bge-m3` y el LLM del curso) y Qdrant (`docker compose up -d`).
#
# Usaremos la colección `n6_arquitectura` (solo de este nivel).

# %% [markdown]
# ## La biblioteca con dos turnos
#
# - **Turno noche (ingesta, offline):** llegan libros, se catalogan y se ordenan. Nadie espera.
# - **Turno día (consulta, online):** alguien pregunta en el mostrador y espera la respuesta.
#
# ```
#  INGESTA:  archivos → texto → trozos → embeddings → Qdrant
#  CONSULTA: pregunta → embedding → buscar top-k → prompt → LLM → respuesta + fuentes
# ```
#
# Primero comprobamos que los servicios estén encendidos.

# %%
import time

import matplotlib.pyplot as plt

from comun import (
    COLECCION,
    MODELO_EMBEDDINGS,
    MODELO_LLM,
    cargar_documentos,
    construir_mensajes,
    embed,
    modelos_instalados,
    trocear_documentos,
)
from comun.config import DIR_SALIDAS

COLECCION_LECCION = "n6_arquitectura"


def comprobar_servicios():
    """Avisa con un mensaje claro si falta algo."""
    try:
        modelos = modelos_instalados()
    except Exception:
        raise SystemExit("❌ No encuentro Ollama. Ábrelo (o ejecuta `ollama serve`) y vuelve a intentarlo.")
    nombres = set(modelos) | {m.removesuffix(":latest") for m in modelos}
    for modelo in (MODELO_EMBEDDINGS, MODELO_LLM):
        if modelo not in nombres:
            raise SystemExit(f"❌ Falta el modelo {modelo}. Descárgalo con: ollama pull {modelo}")
    try:
        from comun import cliente_qdrant

        cliente_qdrant().get_collections()
    except Exception:
        raise SystemExit("❌ No encuentro Qdrant. Ejecuta `docker compose up -d` en la carpeta del curso.")
    print("✅ Ollama y Qdrant listos. LLM:", MODELO_LLM, "· Embeddings:", MODELO_EMBEDDINGS)


comprobar_servicios()

# %% [markdown]
# ## Parte 1: la ingesta (turno noche)
#
# Medimos cada etapa con `time.perf_counter()` (un cronómetro de alta precisión).
# `indexar` de `comun` hace dos cosas: calcula embeddings **y** los guarda en Qdrant,
# así que lo separamos para ver cuál pesa más.

# %%
from comun import cliente_qdrant, crear_coleccion
from qdrant_client.models import PointStruct

tiempos_ingesta = {}

t0 = time.perf_counter()
documentos = cargar_documentos()
tiempos_ingesta["1. leer archivos"] = time.perf_counter() - t0

t0 = time.perf_counter()
trozos = trocear_documentos(documentos)
tiempos_ingesta["2. trocear"] = time.perf_counter() - t0

t0 = time.perf_counter()
vectores = embed([t["texto"] for t in trozos])
tiempos_ingesta["3. embeddings"] = time.perf_counter() - t0

t0 = time.perf_counter()
qc = crear_coleccion(COLECCION_LECCION, dimensiones=vectores.shape[1], recrear=True)
qc.upsert(
    collection_name=COLECCION_LECCION,
    points=[PointStruct(id=i, vector=v.tolist(), payload=t) for i, (t, v) in enumerate(zip(trozos, vectores))],
)
tiempos_ingesta["4. guardar en Qdrant"] = time.perf_counter() - t0

print(f"Documentos: {len(documentos)} · Trozos: {len(trozos)} · Dimensiones: {vectores.shape[1]}")
for etapa, segundos in tiempos_ingesta.items():
    print(f"  {etapa:<22} {segundos * 1000:8.1f} ms")
print("👉 Fíjate: calcular embeddings suele ser lo más caro de la ingesta.")
print("   Por eso en la lección 3 aprenderás a NO recalcularlos si el documento no cambió.")

# %% [markdown]
# ## Parte 2: la consulta (turno día)
#
# Ahora medimos una pregunta completa, etapa por etapa. Usamos `construir_mensajes`
# de `comun` (el prompt RAG del nivel 4) y le pedimos la respuesta al LLM **en streaming**,
# para medir también el **tiempo hasta el primer trozo de texto** (lo que la persona percibe como "espera").

# %%
from comun import chat

pregunta = "¿Cuánto cuesta el Café Aurora y qué lleva?"
tiempos_consulta = {}

t0 = time.perf_counter()
vector_pregunta = embed(pregunta)[0]
tiempos_consulta["1. embedding pregunta"] = time.perf_counter() - t0

t0 = time.perf_counter()
resultado = cliente_qdrant().query_points(
    collection_name=COLECCION_LECCION, query=vector_pregunta.tolist(), limit=4, with_payload=True
)
encontrados = [{**p.payload, "score": p.score} for p in resultado.points]
tiempos_consulta["2. buscar en Qdrant"] = time.perf_counter() - t0

t0 = time.perf_counter()
mensajes = construir_mensajes(pregunta, encontrados)
tiempos_consulta["3. armar prompt"] = time.perf_counter() - t0

t0 = time.perf_counter()
partes, primer_trozo = [], None
for parte in chat(mensajes, temperatura=0.1, stream=True):
    if primer_trozo is None:
        primer_trozo = time.perf_counter() - t0
    partes.append(parte)
tiempos_consulta["4. generar (LLM)"] = time.perf_counter() - t0
respuesta = "".join(partes)

print("Pregunta:", pregunta)
print("Respuesta:", respuesta.strip())
print("\nFuentes:")
for i, t in enumerate(encontrados, start=1):
    print(f"  [{i}] {t['fuente']} › {t['seccion']} (score {t['score']:.3f})")
print("\nTiempos de la consulta:")
for etapa, segundos in tiempos_consulta.items():
    print(f"  {etapa:<24} {segundos * 1000:8.1f} ms")
print(f"  (primer texto visible a los {primer_trozo * 1000:.0f} ms gracias al streaming)")
total = sum(tiempos_consulta.values())
print(f"\nEl LLM se lleva el {100 * tiempos_consulta['4. generar (LLM)'] / total:.0f} % del tiempo de la consulta.")

# %% [markdown]
# ## Visualicemos dónde se va el tiempo
#
# (La primera llamada a un modelo puede tardar más porque Ollama lo carga en memoria;
# si vuelves a ejecutar la celda anterior, verás tiempos menores.)

# %%
DIR_SALIDAS.mkdir(exist_ok=True)
fig, ejes = plt.subplots(1, 2, figsize=(11, 3.8))
for eje, (titulo, datos) in zip(ejes, [("Ingesta (offline)", tiempos_ingesta), ("Consulta (online)", tiempos_consulta)]):
    etiquetas = list(datos)
    eje.barh(etiquetas, [v * 1000 for v in datos.values()], color="#3b5b92")
    eje.invert_yaxis()
    eje.set_title(titulo)
    eje.set_xlabel("milisegundos")
plt.tight_layout()
ruta = DIR_SALIDAS / "n6_tiempos_arquitectura.png"
plt.savefig(ruta, dpi=110)
plt.show()
print("Gráfico guardado en", ruta)

# %% [markdown]
# ## Una sola medición engaña: repite 10 veces
#
# El primer cronometraje puede incluir la **carga del modelo** en memoria (varios segundos) o una
# pausa del sistema. Para hablar en serio de tiempos:
#
# 1. **Calienta** primero (una consulta que no se mide).
# 2. **Repite** la misma consulta 10 veces.
# 3. Reporta la **mediana** (el valor del medio: lo "típico") y el **máximo** (el peor caso que vio alguien).
#
# ```
#  10 mediciones (ms): 31 29 30 28 30 32 29 30 31 250   ← una pausa rara
#  promedio = 52 ms  (lo arrastra el 250)   mediana = 30 ms  (no le afecta)   máximo = 250 ms
# ```
#
# Así puedes comparar con justicia la consulta (que se repite miles de veces) con la ingesta (que se hace una vez).

# %%
import statistics


def medir_consulta(pregunta: str) -> dict:
    t = {}
    t0 = time.perf_counter()
    v = embed(pregunta)[0]
    t["1. embedding pregunta"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    r = cliente_qdrant().query_points(collection_name=COLECCION_LECCION, query=v.tolist(), limit=4, with_payload=True)
    trozos_r = [{**p.payload, "score": p.score} for p in r.points]
    t["2. buscar en Qdrant"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    msgs = construir_mensajes(pregunta, trozos_r)
    t["3. armar prompt"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    chat(msgs, temperatura=0.1)
    t["4. generar (LLM)"] = time.perf_counter() - t0
    t["TOTAL consulta"] = sum(t.values())
    return t


medir_consulta(pregunta)  # calentamiento: no se cuenta
repeticiones = [medir_consulta(pregunta) for _ in range(10)]

print(f"10 repeticiones de: {pregunta!r}\n")
print(f"{'etapa':<24}{'mediana':>12}{'máximo':>12}")
for etapa in repeticiones[0]:
    valores = [r[etapa] * 1000 for r in repeticiones]
    print(f"{etapa:<24}{statistics.median(valores):>9.1f} ms{max(valores):>9.1f} ms")
total_ingesta = sum(tiempos_ingesta.values()) * 1000
mediana_total = statistics.median(r["TOTAL consulta"] for r in repeticiones) * 1000
print("(Si el máximo es MUCHO mayor que la mediana, casi siempre es Ollama recargando el modelo porque otro programa")
print(" lo usó con otra configuración, o la GPU ocupada en otra cosa: la mediana no se deja engañar por eso.)")
print(f"\nIngesta completa (una sola vez): {total_ingesta:,.0f} ms para {len(trozos)} trozos")
print(f"Una consulta típica (mediana):    {mediana_total:,.0f} ms")
print(f"👉 La ingesta de TODO el corpus cuesta lo mismo que ~{total_ingesta / mediana_total:.1f} consultas.")
print("   Pero la consulta la paga una persona esperando, cada vez. Por eso se optimiza primero la consulta (el LLM).")

# %% [markdown]
# ## Los componentes de la app (y dónde vive cada decisión)
#
# Cuando construyas la app (lecciones 4-6) cada decisión tendrá su lugar.
# Esta tabla es tu "mapa" para no perderte.

# %%
componentes = [
    ("Lector de archivos", "ingesta", "comun.cargar_documentos / leer_pdf", "formatos aceptados (md, txt, pdf)"),
    ("Troceador", "ingesta", "comun.trocear_markdown", "tamaño y solapamiento de los trozos"),
    ("Modelo de embeddings", "ambas", f"Ollama · {MODELO_EMBEDDINGS}", "¡el mismo al indexar y al buscar!"),
    ("Base vectorial", "ambas", f"Qdrant · colección '{COLECCION}'", "nombre de la colección"),
    ("Reformulador", "consulta", "LLM + historial", "cuántos turnos recordar"),
    ("Buscador", "consulta", "comun.buscar / buscar_hibrido", "k, semántica o híbrida"),
    ("Generador", "consulta", f"Ollama · {MODELO_LLM}", "prompt, temperatura, modelo"),
    ("Interfaz", "consulta", "Streamlit (app/app.py)", "qué se muestra: fuentes, scores, tiempos"),
]
print(f"{'Componente':<22}{'Parte':<10}{'Implementación':<38}Decisión principal")
print("-" * 105)
for nombre, parte, impl, decision in componentes:
    print(f"{nombre:<22}{parte:<10}{impl:<38}{decision}")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Vuelve a ejecutar la celda de la consulta: ¿bajó el tiempo del LLM ahora que el modelo ya está cargado?
# 2. Cambia `limit=4` por `limit=8` en la búsqueda. ¿Cambia mucho el tiempo de Qdrant? ¿Y el del LLM (prompt más largo)?
# 3. Haz una pregunta que pida una respuesta larga ("Explícame toda la historia de Nébula Café"). ¿Qué pasa con el tiempo de generación?
# 4. En la ingesta, cambia `trocear_documentos(documentos)` por `trocear_documentos(documentos, tamano=300)`: más trozos → ¿más tiempo de embeddings?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué la ingesta puede tardar minutos pero la consulta debería tardar segundos?
# 2. ¿Qué componente aparece en **ambas** partes y por qué tiene que ser exactamente el mismo?
# 3. Si tu app se siente lenta, ¿qué etapa optimizarías primero según tus mediciones?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque en la ingesta nadie está esperando (se hace una vez, al cambiar los documentos); en la consulta hay una persona esperando cada mensaje.
# 2. El modelo de embeddings (y la colección): los vectores de la pregunta y de los trozos deben vivir en el mismo "mapa de significados" para poder compararlos.
# 3. Casi siempre la generación del LLM: usar streaming, pedir respuestas breves, menos trozos en el prompt, o un modelo más rápido. La búsqueda en Qdrant suele tardar milisegundos.
#
# </details>
