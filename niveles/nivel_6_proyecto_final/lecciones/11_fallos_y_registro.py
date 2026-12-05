# %% [markdown]
# # Lección 11 · Cuando algo falla: reintentos, mensajes claros y un registro de cada consulta
#
# **Objetivo:** preparar tu app para el mundo real, donde Qdrant se apaga, Ollama tarda en despertar
# y nadie te avisa cuando una respuesta salió mal.
#
# 1. **Fallos**: qué ve la persona si Qdrant u Ollama no responden, sin manejo y con manejo
#    (timeout + reintentos con espera creciente + mensaje claro o "plan B" con BM25).
# 2. **Modelo frío**: la primera pregunta después de un rato tarda mucho más (y puede romper un timeout corto).
# 3. **Registro (JSONL)**: anotar cada consulta con sus tiempos y su 👍/👎 para encontrar las peores.
#
# **Tiempo estimado:** 35 minutos.
#
# **Necesitas encendido:** Ollama (`bge-m3` + LLM) y Qdrant. **No apagamos nada de verdad**: simulamos el
# servicio caído apuntando a un puerto donde no hay nadie escuchando (6399 y 11499).
# Colección: `n6_produccion`.

# %%
import inspect
import json
import statistics
import sys
import time

import numpy as np
import ollama
import requests
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from comun import (
    ARCHIVO_EVALUACION,
    MODELO_EMBEDDINGS,
    MODELO_LLM,
    OLLAMA_URL,
    QDRANT_URL,
    cargar_documentos,
    cliente_qdrant,
    embed,
    indexar,
    modelos_instalados,
    tokenizar,
    trocear_documentos,
)
from comun.config import DIR_SALIDAS, RAIZ
from comun.rag import construir_mensajes

try:
    nombres = {m.removesuffix(":latest") for m in modelos_instalados()}
    cliente_qdrant().get_collections()
except Exception:
    raise SystemExit("❌ Necesito Ollama y Qdrant encendidos (abre Ollama y ejecuta `docker compose up -d`).")
for modelo in (MODELO_EMBEDDINGS, MODELO_LLM):
    if modelo not in nombres:
        raise SystemExit(f"❌ Falta el modelo {modelo}. Descárgalo con: ollama pull {modelo}")

COLECCION_LECCION = "n6_produccion"
trozos = trocear_documentos(cargar_documentos())
indexar(trozos, COLECCION_LECCION, recrear=True)
print(f"Indexé {len(trozos)} trozos en '{COLECCION_LECCION}'.")

# %% [markdown]
# ## Parte 1 · Qdrant "apagado"
#
# **Sin manejo**, la excepción sube hasta Streamlit y la persona ve un recuadro rojo con un *traceback* en inglés.
# Nosotros lo imitamos imprimiendo el tipo de error y su primera línea.

# %%
qdrant_caido = QdrantClient(url="http://127.0.0.1:6399", timeout=2, check_compatibility=False)


def buscar_en(cliente: QdrantClient, pregunta: str, k: int = 4) -> list[dict]:
    r = cliente.query_points(COLECCION_LECCION, query=embed(pregunta)[0].tolist(), limit=k, with_payload=True)
    return [{**p.payload, "score": p.score} for p in r.points]


pregunta = "¿Qué código de cliente doy al llamar al soporte técnico?"
t0 = time.perf_counter()
try:
    buscar_en(qdrant_caido, pregunta)
except Exception as e:
    print(f"SIN MANEJO (tras {time.perf_counter() - t0:.1f} s) la persona ve:")
    print(f"   🟥 {type(e).__name__}: {str(e).splitlines()[0][:120]}")
    print("   ...y el chat queda roto: no sabe si fue su culpa, si debe esperar o a quién avisar.")

# %% [markdown]
# **Con manejo** hacemos tres cosas:
#
# 1. **Timeout** corto (2 s): no dejar a la persona esperando para siempre.
# 2. **Reintentos con espera creciente** (*backoff exponencial*): 0,5 s → 1 s → 2 s. Muchos fallos son de un
#    segundo (Docker reiniciando) y reintentar con calma los salva sin saturar al servicio.
# 3. Si igual falla: **mensaje claro** + **plan B**. Aquí el plan B es **BM25** (nivel 5), que no necesita
#    Qdrant ni embeddings: busca por palabras en los trozos que tenemos en memoria. Peor que la semántica, mejor que nada.
#    A esto se le llama **degradación elegante**.

# %%
def con_reintentos(funcion, intentos: int = 3, espera_inicial: float = 0.5, avisar=print):
    """Llama a funcion(); si falla, espera 0,5 s, 1 s, 2 s... y vuelve a intentar. Al final relanza el error."""
    espera = espera_inicial
    for intento in range(1, intentos + 1):
        try:
            return funcion()
        except Exception as e:
            if intento == intentos:
                raise
            avisar(f"   intento {intento} falló ({type(e).__name__}); reintento en {espera:.1f} s")
            time.sleep(espera)
            espera *= 2


bm25 = BM25Okapi([tokenizar(t["texto"]) for t in trozos])


def buscar_bm25_local(pregunta: str, k: int = 4) -> list[dict]:
    puntajes = bm25.get_scores(tokenizar(pregunta))
    return [{**trozos[i], "score": float(puntajes[i])} for i in np.argsort(-puntajes)[:k]]


def buscar_robusto(cliente: QdrantClient, pregunta: str) -> tuple[list[dict], str | None]:
    try:
        return con_reintentos(lambda: buscar_en(cliente, pregunta)), None
    except Exception:
        aviso = ("⚠️ El buscador principal (Qdrant) no responde. Te muestro resultados por palabras clave (menos "
                 "precisos). Si eres quien administra la app: `docker compose up -d`.")
        return buscar_bm25_local(pregunta), aviso


t0 = time.perf_counter()
resultados, aviso = buscar_robusto(qdrant_caido, pregunta)
print(f"CON MANEJO (tras {time.perf_counter() - t0:.1f} s) la persona ve:")
print("  ", aviso)
print("   fuentes:", [f"{t['fuente']} › {t['seccion']}" for t in resultados[:2]])
print("   ¿el dato NB-2207 está en lo encontrado?", any("NB-2207" in t["texto"] for t in resultados))
resultados_ok, aviso_ok = buscar_robusto(cliente_qdrant(), pregunta)
print("\nCon Qdrant funcionando no hay aviso:", aviso_ok, "· fuente principal:", resultados_ok[0]["fuente"])

# %% [markdown]
# ## Parte 1b · Ollama "apagado"
#
# Sin Ollama no hay embeddings **ni** LLM. El plan B no puede redactar, pero sí puede mostrar los fragmentos
# más relevantes (BM25) para que la persona lea la respuesta ella misma.

# %%
ollama_caido = ollama.Client(host="http://127.0.0.1:11499", timeout=2)
t0 = time.perf_counter()
try:
    ollama_caido.chat(model=MODELO_LLM, messages=[{"role": "user", "content": pregunta}])
except Exception as e:
    print(f"SIN MANEJO (tras {time.perf_counter() - t0:.1f} s): 🟥 {type(e).__name__}: {str(e)[:100]}")


def responder_robusto(cliente_llm: ollama.Client, pregunta: str) -> str:
    trozos_r = buscar_bm25_local(pregunta, k=2)  # no depende de Ollama
    try:
        r = con_reintentos(lambda: cliente_llm.chat(model=MODELO_LLM, messages=construir_mensajes(pregunta, trozos_r),
                                                    options={"temperature": 0}))
        return r.message.content.strip()
    except Exception:
        extracto = trozos_r[0]["texto"][:200].replace("\n", " ")
        return (f"⚠️ El modelo de lenguaje no responde ahora (¿Ollama está abierto?). Mientras tanto, este fragmento "
                f"parece responder tu pregunta ({trozos_r[0]['fuente']}): «{extracto}…»")


t0 = time.perf_counter()
print(f"\nCON MANEJO (tras ", end="")
texto = responder_robusto(ollama_caido, pregunta)
print(f"{time.perf_counter() - t0:.1f} s):\n   {texto}")

# %% [markdown]
# ## Parte 2 · El modelo frío
#
# Ollama descarga un modelo de la memoria después de un rato sin uso (5 minutos por defecto, el parámetro
# `keep_alive`). La siguiente pregunta tiene que **cargarlo otra vez**: varios segundos extra.
# Lo simulamos con `keep_alive=0` ("descárgalo apenas termines").
#
# ⚠️ Esto descarga el LLM también para otros programas que lo estén usando en tu PC (solo les costará recargarlo).

# %%
cliente = ollama.Client(host=OLLAMA_URL)
mensaje = [{"role": "user", "content": "Responde solo: ok"}]


def cronometrar(c: ollama.Client, **kwargs) -> tuple[float, float]:
    t0 = time.perf_counter()
    r = c.chat(model=MODELO_LLM, messages=mensaje, options={"temperature": 0, "num_predict": 3}, **kwargs)
    return time.perf_counter() - t0, (r.load_duration or 0) / 1e9


def descargar_modelo() -> None:
    """keep_alive=0: Ollama descarga el modelo apenas responde. La descarga tarda un instante: esperamos a verla."""
    cronometrar(cliente, keep_alive=0)
    for _ in range(20):
        cargados = [m.model for m in cliente.ps().models]
        if not any(m.startswith(MODELO_LLM) for m in cargados):
            return
        time.sleep(0.25)


descargar_modelo()
frio, carga_frio = cronometrar(cliente)
caliente, carga_caliente = cronometrar(cliente)
print(f"Modelo frío:     {frio:5.2f} s  (de ellos, {carga_frio:.2f} s cargando el modelo en memoria)")
print(f"Modelo caliente: {caliente:5.2f} s  (carga: {carga_caliente:.2f} s)")
if carga_frio < 0.3:
    print("(Otro programa recargó el modelo justo entre medio: vuelve a ejecutar la celda para ver el arranque en frío.)")

descargar_modelo()
impaciente = ollama.Client(host=OLLAMA_URL, timeout=1.5)
try:
    cronometrar(impaciente)
    print("Con timeout de 1,5 s y modelo frío: respondió a tiempo (tu PC carga muy rápido, u otro programa ya lo cargó).")
except Exception as e:
    print(f"Con timeout de 1,5 s y modelo frío: 🟥 {type(e).__name__} → ¡una falla FALSA! El servicio estaba bien.")
cronometrar(cliente)  # lo dejamos cargado otra vez
print("\n👉 Remedios: 'calentar' el modelo al arrancar la app (una pregunta tonta), usar keep_alive más largo")
print("   (por ejemplo keep_alive='30m') y que el timeout de la PRIMERA llamada considere la carga.")

# %% [markdown]
# ## Parte 3 · Un registro de cada consulta (JSONL)
#
# Sin registro, solo sabes que "a veces anda lento" o "a veces responde mal". Con un registro sabes **cuáles**.
# Usamos **JSONL** (*JSON Lines*): un JSON por línea, que se agrega al final sin reescribir el archivo.
#
# ```
# {"tipo": "consulta", "id": "a1b2", "pregunta": "...", "autonoma": "...", "ids": [...], "scores": [...],
#  "latencias": {"reformular": 0.0, "embedding": 0.02, "buscar": 0.01, "generar": 1.3, "total": 1.33}, ...}
# {"tipo": "feedback", "id": "a1b2", "valor": 0}        ← el 👎 llega después, cuando la persona vota
# ```
#
# El código está en `observabilidad/registro.py` (el paso 3 de Streamlit lo usa con botones 👍/👎).
# Nada de caja negra: imprimimos la función principal.

# %%
sys.path.insert(0, str(RAIZ / "niveles" / "nivel_6_proyecto_final" / "observabilidad"))
sys.path.insert(0, str(RAIZ / "app"))
import logica  # noqa: E402  (app/logica.py, para reformular igual que la app)
import registro  # noqa: E402

print(inspect.getsource(registro.registrar))
ARCHIVO = DIR_SALIDAS / "n6_registro_leccion11.jsonl"
ARCHIVO.unlink(missing_ok=True)
from comun import chat  # noqa: E402


def consulta_registrada(pregunta: str, historial: list[dict], debe_contener: str | None) -> dict:
    lat = {}
    t0 = time.perf_counter()
    autonoma = logica.reformular(historial, pregunta) if historial else pregunta
    lat["reformular"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    vector = embed(autonoma)[0]
    lat["embedding"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    r = cliente_qdrant().query_points(COLECCION_LECCION, query=vector.tolist(), limit=4, with_payload=True)
    trozos_r = [{**p.payload, "score": p.score} for p in r.points]
    lat["buscar"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    respuesta = chat(construir_mensajes(autonoma, trozos_r), temperatura=0.0)
    lat["generar"] = time.perf_counter() - t0
    lat["total"] = sum(lat.values())
    id_c = registro.registrar({"pregunta": pregunta, "autonoma": autonoma, "ids": [t.get("id") for t in trozos_r],
                               "scores": [round(t["score"], 4) for t in trozos_r],
                               "latencias": {k: round(v, 4) for k, v in lat.items()},
                               "modelo_llm": MODELO_LLM, "modelo_emb": MODELO_EMBEDDINGS, "respuesta": respuesta},
                              archivo=ARCHIVO)
    # 👍/👎 SIMULADO: en la app lo da la persona; aquí votamos 👍 si la respuesta contiene el dato esperado
    if debe_contener:
        registro.guardar_feedback(id_c, int(debe_contener.lower() in respuesta.lower()), archivo=ARCHIVO)
    return lat


evaluacion = json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
lote = [(p["pregunta"], [], p.get("debe_contener")) for p in evaluacion[:12]]
lote += [("¿Y qué ingredientes lleva?", [{"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
                                          {"role": "assistant", "content": "El Café Aurora cuesta $3.900."}], "cardamomo")]
for preg, hist, dato in lote:
    consulta_registrada(preg, hist, dato)
print(f"Registré {len(lote)} consultas en {ARCHIVO.name}. Primera línea del archivo:")
print("  ", ARCHIVO.read_text(encoding="utf-8").splitlines()[0][:230], "...")

# %% [markdown]
# ## El panel: p50, p95 y las 5 peores
#
# - **p50** (mediana): lo que tarda una consulta típica.
# - **p95**: el tiempo que **no** supera el 95 % de las consultas. Dicho al revés: 1 de cada 20 personas espera
#   eso o más. Es lo que la gente recuerda ("a veces se pega").
#
# Ojo: con 13 consultas el p95 es casi el máximo. Con cientos de consultas reales se vuelve estable.

# %%
filas = registro.leer_registro(ARCHIVO)
print(f"{'etapa':<12}{'p50':>9}{'p95':>9}")
for etapa in ("reformular", "embedding", "buscar", "generar", "total"):
    p = registro.percentiles([f["latencias"][etapa] for f in filas])
    print(f"{etapa:<12}{p['p50']:>8.2f}s{p['p95']:>8.2f}s")

votadas = [f for f in filas if f["feedback"] is not None]
print(f"\n👍 {sum(f['feedback'] == 1 for f in votadas)} · 👎 {sum(f['feedback'] == 0 for f in votadas)} (de {len(votadas)} votadas)")
print("\nLas 5 peores consultas (primero las 👎, luego las de score más bajo):")
peores = sorted(filas, key=lambda f: (f["feedback"] != 0, f["scores"][0]))[:5]
for f in peores:
    voto = {1: "👍", 0: "👎", None: "–"}[f["feedback"]]
    print(f"  {voto} score top-1 {f['scores'][0]:.3f} · {f['latencias']['total']:.2f}s · {f['pregunta'][:60]}")
print("\nLas 3 más lentas:")
for f in sorted(filas, key=lambda f: -f["latencias"]["total"])[:3]:
    print(f"  {f['latencias']['total']:.2f}s (generar {f['latencias']['generar']:.2f}s) · {f['pregunta'][:60]}")

# %% [markdown]
# ## Y Qdrant, ¿cómo está?
#
# Qdrant expone dos direcciones pensadas para vigilarlo:
#
# - `/healthz`: responde "healthz check passed" si está vivo. Ideal para que Docker o un monitor lo revise solo.
# - `/metrics`: números en formato **Prometheus** (texto: `nombre{etiquetas} valor`): cuántas colecciones hay,
#   cuántos vectores, cuántas peticiones respondió y con qué código.

# %%
print("GET /healthz →", requests.get(f"{QDRANT_URL}/healthz", timeout=5).text.strip())
metricas = requests.get(f"{QDRANT_URL}/metrics", timeout=5).text.splitlines()
interesantes = [l for l in metricas if l.startswith(("collections_total", "collections_vector_total"))
                or (l.startswith("collection_vectors") and COLECCION_LECCION in l)
                or (l.startswith("rest_responses_total") and "points/query" in l)]
print("GET /metrics (algunas líneas):")
for linea in interesantes[:8]:
    print("  ", linea)
print("👉 status=\"400\" o \"500\" que crecen = algo está fallando. Con Prometheus + Grafana esto se grafica solo.")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Cambia `intentos=3` por `intentos=5` en `con_reintentos`: ¿cuánto tarda ahora en rendirse? (0,5+1+2+4 s…)
# 2. Ejecuta `docker stop qdrant`, vuelve a correr la parte 1 con `cliente_qdrant()` en vez de `qdrant_caido`
#    y después `docker start qdrant`. ¿El plan B se activa solo?
# 3. Abre la app del paso 3 (lección 6), vota 👍/👎 varias respuestas y mira `salidas/n6_registro.jsonl`.
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué reintentar con espera **creciente** y no inmediatamente, una y otra vez?
# 2. ¿Qué te dice el p95 que no te dice el promedio?
# 3. Un timeout de 1,5 s falla "a veces" en la primera pregunta de la mañana. ¿Qué está pasando?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque muchos fallos son momentáneos: esperar un poco da tiempo a que el servicio vuelva, y no lo saturas con reintentos seguidos.
# 2. Cuánto espera el 5 % más lento de las personas: los casos "se pegó" que el promedio esconde.
# 3. El modelo está frío (Ollama lo descargó por inactividad) y cargarlo toma más que el timeout: es una falla falsa. Calienta el modelo o sube el timeout de la primera llamada.
#
# </details>
