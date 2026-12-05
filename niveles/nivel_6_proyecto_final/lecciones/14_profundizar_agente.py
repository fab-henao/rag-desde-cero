# %% [markdown]
# # Lección 14 · 🔎 Profundizar: un agente que decide cuándo buscar (opcional)
#
# **Toda esta lección es opcional.** Hasta ahora tu RAG hace **una** búsqueda por pregunta. Un **agente** es un
# LLM en un bucle que puede **usar herramientas** (aquí, una sola: `buscar(consulta)`) tantas veces como crea
# necesario, y decide cuándo ya tiene suficiente para responder.
#
# ```
#  pregunta ──▶ LLM ──¿quiere usar una herramienta?──sí──▶ buscar("...") ──▶ resultados ──┐
#                ▲                                                                       │
#                └───────────────────────────────────────────────────────────────────────┘
#                └──no──▶ respuesta final            (máximo 3 búsquedas, para no girar para siempre)
# ```
#
# ¿Para qué? Para preguntas de **dos saltos** (*multi-hop*): "¿cuánto pago por un Café Aurora con leche de coco?"
# necesita el precio de la bebida **y** el recargo de la leche, que están en trozos distintos.
#
# Usamos `llama3.1:8b` porque sabe usar herramientas (*tool calling*). **Tiempo estimado:** 30 minutos
# (la ejecución tarda 1-3 minutos). Colección: `n6_agente`.

# %%
import statistics
import time

from comun import MODELO_EMBEDDINGS, buscar, cargar_documentos, cliente_qdrant, indexar, modelos_instalados, trocear_documentos
from comun.llm import cliente_ollama
from comun.rag import construir_mensajes

MODELO_AGENTE = "llama3.1:8b"
try:
    nombres = {m.removesuffix(":latest") for m in modelos_instalados()}
    cliente_qdrant().get_collections()
except Exception:
    raise SystemExit("❌ Necesito Ollama y Qdrant encendidos (abre Ollama y ejecuta `docker compose up -d`).")
HAY_MODELO = MODELO_AGENTE in nombres and MODELO_EMBEDDINGS in nombres
if not HAY_MODELO:
    print(f"⚠️ Falta {MODELO_AGENTE} (o {MODELO_EMBEDDINGS}). Esta lección opcional se salta. "
          f"Instálalo con: ollama pull {MODELO_AGENTE}")

COLECCION_LECCION = "n6_agente"
if HAY_MODELO:
    indexar(trocear_documentos(cargar_documentos()), COLECCION_LECCION, recrear=True)

# %% [markdown]
# ## La herramienta y el bucle
#
# A Ollama le describimos la herramienta en JSON (nombre, para qué sirve, qué parámetros recibe).
# Si el modelo quiere usarla, en vez de texto devuelve un `tool_call` con los argumentos. Nosotros **ejecutamos**
# la búsqueda, le devolvemos el resultado como un mensaje con `role: "tool"` y volvemos a llamar al modelo.

# %%
HERRAMIENTA = {
    "type": "function",
    "function": {
        "name": "buscar",
        "description": "Busca en los documentos internos de Nébula Café (menú, precios, locales, wifi, máquina de "
                       "café, historia, políticas del equipo). Devuelve los 3 fragmentos más parecidos a la consulta.",
        "parameters": {"type": "object", "required": ["consulta"],
                       "properties": {"consulta": {"type": "string", "description": "Qué buscar, en español"}}},
    },
}
SISTEMA_AGENTE = """Eres el asistente de Nébula Café. Para responder usa la herramienta buscar: puedes llamarla
varias veces con consultas distintas si la pregunta necesita varios datos. Cuando tengas los datos, responde en
español, en pocas frases, solo con lo que encontraste. Si haces cuentas, muéstralas."""
MAX_BUSQUEDAS = 3


def herramienta_buscar(consulta: str) -> str:
    trozos = buscar(consulta, k=3, coleccion=COLECCION_LECCION)
    return "\n\n".join(f"[{t['fuente']} › {t['seccion']}]\n{t['texto']}" for t in trozos)


def agente(pregunta: str, mostrar_traza: bool = False) -> dict:
    mensajes = [{"role": "system", "content": SISTEMA_AGENTE}, {"role": "user", "content": pregunta}]
    busquedas, t0 = [], time.perf_counter()
    for paso in range(1, MAX_BUSQUEDAS + 2):
        puede_buscar = len(busquedas) < MAX_BUSQUEDAS
        r = cliente_ollama.chat(model=MODELO_AGENTE, messages=mensajes, options={"temperature": 0},
                                tools=[HERRAMIENTA] if puede_buscar else None)
        llamadas = r.message.tool_calls or []
        if not llamadas:
            if mostrar_traza:
                print(f"   paso {paso}: 💬 responde → {r.message.content.strip()[:160]}")
            return {"respuesta": r.message.content.strip(), "busquedas": busquedas, "segundos": time.perf_counter() - t0}
        mensajes.append(r.message)
        for llamada in llamadas[: MAX_BUSQUEDAS - len(busquedas)]:
            consulta = str(llamada.function.arguments.get("consulta", pregunta))
            resultado = herramienta_buscar(consulta)
            busquedas.append(consulta)
            if mostrar_traza:
                fuentes = [l.strip("[]") for l in resultado.splitlines() if l.startswith("[")]
                print(f"   paso {paso}: 🔎 buscar({consulta!r}) → {fuentes}")
            mensajes.append({"role": "tool", "content": resultado, "tool_name": "buscar"})
    return {"respuesta": "(sin respuesta: se acabaron los pasos)", "busquedas": busquedas, "segundos": time.perf_counter() - t0}


def rag_un_paso(pregunta: str) -> dict:
    t0 = time.perf_counter()
    trozos = buscar(pregunta, k=3, coleccion=COLECCION_LECCION)
    r = cliente_ollama.chat(model=MODELO_AGENTE, messages=construir_mensajes(pregunta, trozos), options={"temperature": 0})
    return {"respuesta": r.message.content.strip(), "busquedas": [pregunta], "segundos": time.perf_counter() - t0}


if HAY_MODELO:
    cliente_ollama.chat(model=MODELO_AGENTE, messages=[{"role": "user", "content": "ok"}], options={"num_predict": 1})
    print("Traza del agente para una pregunta de dos saltos:")
    print("❓ Si pido un Café Aurora con leche de coco, ¿cuánto pago en total?")
    agente("Si pido un Café Aurora con leche de coco, ¿cuánto pago en total?", mostrar_traza=True)

# %% [markdown]
# ## Agente vs RAG de un paso: 6 preguntas de dos saltos y 6 simples
#
# Una respuesta cuenta como correcta si contiene **todos** los datos clave (sin distinguir mayúsculas).

# %%
DOS_SALTOS = [
    ("Si pido un Café Aurora con leche de coco, ¿cuánto pago en total?", ["4.300"]),
    ("¿A quién llamo si la máquina marca un fallo del caudalímetro y qué código de cliente doy?", ["técnica andes", "nb-2207"]),
    ("¿En qué año se fundó Nébula Café y en qué ciudad se tuesta su café?", ["2019", "quilpué"]),
    ("¿Cuántas órbitas acumulo si compro un Sándwich Saturno?", ["5 órbita"]),
    ("¿El local donde se fundó Nébula Café tiene acceso sin escalones?", ["tercer piso"]),
    ("¿Cuánto cuesta en total el menú de desayuno más un Alfajor Lunar?", ["7.400"]),
]
SIMPLES = [
    ("¿Cuánto cuesta el Café Aurora?", ["3.900"]),
    ("La máquina muestra el código E-47, ¿qué significa?", ["caudalímetro"]),
    ("¿Cuántos días de vacaciones al año me corresponden?", ["15"]),
    ("¿Dónde encuentro la contraseña del wifi?", ["ticket"]),
    ("¿En qué ciudad se tuesta el café?", ["quilpué"]),
    ("¿Qué código de cliente doy al llamar al soporte técnico?", ["nb-2207"]),
]


def correcta(respuesta: str, claves: list[str]) -> bool:
    texto = respuesta.lower().replace("$", "")
    return all(c in texto for c in claves)


if HAY_MODELO:
    tabla = {}
    for grupo, preguntas in (("dos saltos", DOS_SALTOS), ("simples", SIMPLES)):
        for nombre, sistema in (("RAG 1 paso", rag_un_paso), ("Agente", agente)):
            filas = [sistema(p) | {"ok": None} for p, _ in preguntas]
            for f, (_, claves) in zip(filas, preguntas):
                f["ok"] = correcta(f["respuesta"], claves)
            tabla[(grupo, nombre)] = filas
    print(f"{'grupo':<12}{'sistema':<12}{'aciertos':>10}{'búsquedas/pregunta':>21}{'latencia mediana':>18}")
    for (grupo, nombre), filas in tabla.items():
        print(f"{grupo:<12}{nombre:<12}{sum(f['ok'] for f in filas):>7}/6{statistics.mean(len(f['busquedas']) for f in filas):>18.1f}"
              f"{statistics.median(f['segundos'] for f in filas):>16.1f} s")
    print("\nDetalle de las preguntas de dos saltos:")
    for i, (p, _) in enumerate(DOS_SALTOS):
        a, b = tabla[("dos saltos", "RAG 1 paso")][i], tabla[("dos saltos", "Agente")][i]
        print(f"\n❓ {p}")
        print(f"   RAG 1 paso {'✅' if a['ok'] else '❌'}: {a['respuesta'][:140]}")
        print(f"   Agente     {'✅' if b['ok'] else '❌'} ({len(b['busquedas'])} búsquedas: {b['busquedas']}): {b['respuesta'][:140]}")

# %% [markdown]
# ## ¿Cuándo vale la pena un agente? (lo que salió en mi PC te sorprenderá)
#
# En mi PC: **RAG de 1 paso 6/6 y 6/6; agente 4/6 en dos saltos y 6/6 en simples**, con ~1 búsqueda por
# pregunta y más latencia. ¿Por qué perdió el agente justo donde debía ganar?
#
# - Nuestro corpus es **chico** (40 trozos grandes) y con k = 3 **una sola búsqueda ya trae los dos datos**
#   (el precio del Aurora y el recargo de la leche están en el top-3). El agente no tenía nada que ganar.
# - El agente decidió buscar **una sola vez** casi siempre, y con una consulta peor que la pregunta original
#   (buscó solo "Sándwich Saturno" y se olvidó de las órbitas) → se equivocó de una forma nueva.
# - Cada vuelta al LLM suma latencia.
#
# **Gana** cuando los datos están realmente separados (corpus grande, k chico, documentos distintos que no salen
# juntos) y el modelo sabe dividir la pregunta. Por eso: **mide antes de adoptar un agente**, ponle un límite de
# búsquedas y mira siempre la traza (sin traza, un agente es una caja negra).
#
# ## 🧪 Experimenta
#
# 1. Cambia `k=3` por `k=1` en `herramienta_buscar` y en `rag_un_paso` (los datos ya no salen juntos). ¿Ahora quién gana en dos saltos?
# 1b. Sube `MAX_BUSQUEDAS` a 5. ¿Mejora en dos saltos? ¿Cuánto sube la latencia?
# 2. Cambia `MODELO_AGENTE` por `gemma3:4b`. ¿Sabe usar la herramienta? (Pista: no todos los modelos la soportan.)
# 3. Escribe una pregunta de **tres** saltos y mira la traza.
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué diferencia hay entre el RAG de un paso y un agente?
# 2. ¿Por qué hay que limitar las búsquedas del agente?
# 3. ¿Qué tipo de pregunta justifica la latencia extra de un agente?
#
# <details><summary>Respuestas</summary>
#
# 1. El RAG de un paso siempre busca una vez con la pregunta tal cual; el agente decide si buscar, qué buscar y cuántas veces.
# 2. Para que no gire indefinidamente (costo y latencia) y para acotar sus errores.
# 3. Las de varios saltos: las que necesitan combinar datos de trozos o documentos distintos.
#
# </details>
