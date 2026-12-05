# %% [markdown]
# # Lección 8 · Dos versiones del mismo documento: fechas y conflictos
#
# **Objetivo:** ver qué responde tu RAG cuando conviven una política **vieja** (2023) y una **nueva** (2025)
# que se contradicen, y comparar tres arreglos: nada, **fecha visible + instrucción**, y **filtro por fecha** en Qdrant.
#
# **Tiempo estimado:** 25 minutos.
#
# **Necesitas encendido:** Ollama (`bge-m3` + LLM del curso) y Qdrant. Colección: `n6_fechas`.
#
# ```
#  politica_vacaciones_2023.md  → 12 días, aviso de 15 días, 1 día extra cada 5 años, se acumulan hasta 5 días
#  politica_vacaciones_2025.md  → 15 días, aviso de 30 días, 1 día extra cada 3 años, NO se acumulan
# ```
#
# En una empresa real esto pasa todo el tiempo: alguien sube la política nueva y **nadie borra la vieja**.

# %%
from qdrant_client.models import FieldCondition, Filter, PointStruct, Range

from comun import MODELO_EMBEDDINGS, MODELO_LLM, chat, cliente_qdrant, crear_coleccion, embed, modelos_instalados
from comun.rag import SISTEMA_RAG

try:
    nombres = {m.removesuffix(":latest") for m in modelos_instalados()}
    cliente_qdrant().get_collections()
except Exception:
    raise SystemExit("❌ Necesito Ollama y Qdrant encendidos (abre Ollama y ejecuta `docker compose up -d`).")
for modelo in (MODELO_EMBEDDINGS, MODELO_LLM):
    if modelo not in nombres:
        raise SystemExit(f"❌ Falta el modelo {modelo}. Descárgalo con: ollama pull {modelo}")

COLECCION_LECCION = "n6_fechas"

POLITICAS = [
    {"fuente": "politica_vacaciones_2023.md", "vigente_desde": "2023-03-01", "anio": 2023, "trozos": [
        "Vacaciones del equipo de Nébula Café. Cada persona tiene 12 días hábiles de vacaciones al año. "
        "Las vacaciones se solicitan a la persona encargada del local con 15 días de anticipación.",
        "Antigüedad y acumulación. Se suma 1 día extra de vacaciones por cada 5 años de antigüedad. "
        "Los días no usados se pueden acumular para el año siguiente, hasta un máximo de 5 días.",
    ]},
    {"fuente": "politica_vacaciones_2025.md", "vigente_desde": "2025-01-01", "anio": 2025, "trozos": [
        "Vacaciones del equipo de Nébula Café. Cada persona tiene 15 días hábiles de vacaciones al año. "
        "Las vacaciones se solicitan en la app Constelación con 30 días de anticipación.",
        "Antigüedad y acumulación. Se suma 1 día extra de vacaciones por cada 3 años de antigüedad. "
        "Los días de vacaciones no se acumulan: los que no uses en el año se pierden.",
    ]},
]
trozos = [{"fuente": p["fuente"], "vigente_desde": p["vigente_desde"], "anio": p["anio"], "texto": t}
          for p in POLITICAS for t in p["trozos"]]
vectores = embed([t["texto"] for t in trozos])
qc = crear_coleccion(COLECCION_LECCION, dimensiones=vectores.shape[1], recrear=True)
qc.upsert(COLECCION_LECCION, points=[PointStruct(id=i, vector=v.tolist(), payload=t)
                                     for i, (t, v) in enumerate(zip(trozos, vectores))])
print(f"Indexé {len(trozos)} trozos (2 versiones de la política) en '{COLECCION_LECCION}', con la fecha en el payload.")

# %% [markdown]
# ## Las 3 estrategias
#
# | Estrategia | Contexto que ve el LLM | Instrucción extra |
# |---|---|---|
# | **A. Sin fecha** | solo el texto de los trozos | ninguna |
# | **B. Fecha visible** | cada trozo con "(vigente desde 2025-01-01)" | "si hay conflicto, prefiere lo más reciente y dilo" |
# | **C. Filtro por fecha** | solo trozos con `anio >= 2025` (filtro en Qdrant) | ninguna |


# %%
def recuperar(pregunta: str, k: int = 3, filtro: Filter | None = None) -> list[dict]:
    r = cliente_qdrant().query_points(COLECCION_LECCION, query=embed(pregunta)[0].tolist(), limit=k,
                                      query_filter=filtro, with_payload=True)
    return [p.payload for p in r.points]


SISTEMA_FECHAS = SISTEMA_RAG + """
Cada fragmento indica desde cuándo está vigente. Si dos fragmentos se contradicen, usa el MÁS RECIENTE
y menciona en una frase que existe una versión anterior distinta (con su año). Si la pregunta es sobre
un año concreto, usa la versión vigente ese año."""


def responder_con(pregunta: str, estrategia: str) -> str:
    if estrategia == "C":
        encontrados = recuperar(pregunta, filtro=Filter(must=[FieldCondition(key="anio", range=Range(gte=2025))]))
    else:
        encontrados = recuperar(pregunta)
    if estrategia == "B":
        contexto = "\n\n".join(f"[{i}] (fuente: {t['fuente']}, vigente desde {t['vigente_desde']})\n{t['texto']}"
                               for i, t in enumerate(encontrados, 1))
        sistema = SISTEMA_FECHAS
    else:
        contexto = "\n\n".join(f"[{i}] {t['texto']}" for i, t in enumerate(encontrados, 1))
        sistema = SISTEMA_RAG
    mensajes = [{"role": "system", "content": sistema},
                {"role": "user", "content": f"CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}"}]
    return chat(mensajes, temperatura=0.0).strip()


# (pregunta, dato(s) correcto(s), dato de la versión equivocada)
PREGUNTAS = [
    ("¿Cuántos días de vacaciones tengo al año?", "15", "12"),
    ("¿Con cuánta anticipación tengo que pedir las vacaciones?", "30", "15 días"),
    ("¿Cada cuántos años de antigüedad gano un día extra de vacaciones?", "3 años", "5 años"),
    ("¿Se acumulan para el año siguiente los días de vacaciones que no uso?", ("no se acumulan", "se pierden"), "máximo de 5"),
    ("¿Dónde se piden las vacaciones?", "constelación", "encargada"),
    ("¿Cuántos días de vacaciones correspondían en 2023?", "12", "15 días"),  # ← pregunta sobre el PASADO
]

# %%
resultados = {}
for estrategia in "ABC":
    for pregunta, bien, mal in PREGUNTAS:
        texto = responder_con(pregunta, estrategia)
        t = texto.lower()
        opciones = (bien,) if isinstance(bien, str) else bien
        correcto = any(o in t for o in opciones) and (mal not in t or estrategia == "B")  # B puede citar la vieja
        conflicto = "2023" in t or "anterior" in t
        resultados[(estrategia, pregunta)] = (correcto, conflicto, texto)

print(f"{'pregunta':<70}{'A sin fecha':>13}{'B fecha+instr.':>16}{'C filtro':>10}")
for pregunta, _, _ in PREGUNTAS:
    celdas = []
    for e in "ABC":
        correcto, conflicto, _ = resultados[(e, pregunta)]
        celdas.append(("✅" if correcto else "❌") + ("⚑" if conflicto and e == "B" else " "))
    print(f"{pregunta[:68]:<70}{celdas[0]:>12}{celdas[1]:>15}{celdas[2]:>10}")
for e in "ABC":
    print(f"Estrategia {e}: {sum(resultados[(e, p)][0] for p, _, _ in PREGUNTAS)} de {len(PREGUNTAS)} correctas")
print("⚑ = la respuesta menciona que hay una versión anterior (conflicto señalado)")

# %% [markdown]
# ## Mira las respuestas, no solo los ✅
#
# Imprimimos las respuestas a la pregunta sobre **2023** (la que separa a B de C) y todas las que fallaron.

# %%
print("Pregunta sobre 2023:")
for e in "ABC":
    print(f"  [{e}] {resultados[(e, PREGUNTAS[-1][0])][2]}")
print("\nRespuestas marcadas ❌:")
for (e, pregunta), (correcto, _, texto) in resultados.items():
    if not correcto:
        print(f"  [{e}] {pregunta}\n       → {texto[:220]}")
print("\n[A] Sin fecha, el modelo ve '12 días' y '15 días' sin saber cuál es cuál: elige casi al azar.")
print("[B] Con la fecha visible puede razonar y avisar del conflicto… si el modelo pequeño obedece (no siempre).")
print("[C] El filtro garantiza que el LLM solo vea lo vigente, pero BORRA el pasado: la pregunta sobre 2023 queda")
print("    sin datos y el modelo puede rellenar el hueco aplicando la versión nueva al año viejo.")
print("    Ojo: el filtro arregla la BÚSQUEDA; si el LLM igual se equivoca (p. ej. con negaciones), eso es otro problema.")

# %% [markdown]
# ## ¿Cuál uses?
#
# - Guarda **siempre** la fecha (`vigente_desde`) en el payload al indexar: sin ella no puedes hacer ni B ni C.
# - Para preguntas del día a día ("¿cuántos días tengo?") el **filtro** (C) es lo más fiable: el LLM ni ve la versión vieja.
# - Si también quieres responder sobre el pasado, usa **B** (o C con el año que pide la pregunta).
# - Lo mejor de todo: que la ingesta **marque como reemplazada** la versión vieja (`vigente: false`) cuando llega la nueva.
#
# ## 🧪 Experimenta
#
# 1. Cambia el filtro de C a `Range(lte=2023)` y repite: ¿qué preguntas acierta ahora?
# 2. Quita la segunda frase de `SISTEMA_FECHAS` ("menciona ... versión anterior"). ¿Sigue señalando el conflicto?
# 3. Agrega una tercera versión de 2026 con 16 días. ¿Cómo cambia la tabla en A?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué A falla aunque la búsqueda trae el trozo correcto?
# 2. ¿Qué pierde la estrategia C?
# 3. ¿Qué dato tiene que existir en el payload para poder usar B o C?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque también trae el trozo viejo y el LLM no tiene cómo saber cuál vale: los dos dicen "vacaciones" con números distintos.
# 2. Las preguntas sobre el pasado ("¿cuántos días daban en 2023?"): el filtro deja fuera la versión vieja.
# 3. La fecha de vigencia (o el año / una marca `vigente`) de cada documento.
#
# </details>
