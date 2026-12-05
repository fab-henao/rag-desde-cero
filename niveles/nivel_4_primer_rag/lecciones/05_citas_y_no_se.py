# %% [markdown]
# # Lección 4.5 · Citas, "no lo encuentro" y diagnóstico de fallos
#
# **Objetivo:** hacer que tu RAG sea **confiable**: que muestre de dónde saca cada
# dato, que admita cuando no sabe y que tú sepas encontrar qué parte falló cuando
# responde mal.
#
# **Tiempo estimado:** 50 minutos.
#
# **Qué necesitas encendido:** Ollama (con `bge-m3` y el LLM del curso) y Qdrant. El bloque
# opcional 🔎 Profundizar usa también `llama3.1:8b` si lo tienes (si no, se salta).
#
# Un asistente que responde bien el 90 % de las veces pero inventa el 10 % restante
# con total seguridad es peligroso (imagina una respuesta inventada sobre alérgenos).
# Tres herramientas para evitarlo:
#
# ```
#   1. CITAS           "Cuesta $3.900 [1]"  ──► [1] = menu.md › Bebidas de autor
#   2. NO LO ENCUENTRO si no hay información, decirlo en vez de inventar
#   3. DIAGNÓSTICO     ¿falló la búsqueda (recuperación) o la redacción (generación)?
# ```

# %%
import re
import urllib.request

from comun.config import MODELO_LLM, OLLAMA_URL, QDRANT_URL

COLECCION = "n4_nebula"


def servicio_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3):
            return True
    except Exception:
        return False


if not servicio_ok(f"{OLLAMA_URL}/api/version"):
    raise SystemExit("No encuentro Ollama. Ábrelo (o ejecuta `ollama serve`) y vuelve a intentarlo.")
if not servicio_ok(f"{QDRANT_URL}/readyz"):
    raise SystemExit("No encuentro Qdrant. En la carpeta del curso ejecuta: docker compose up -d")

from comun import cargar_documentos, cliente_qdrant, indexar, modelos_instalados, trocear_documentos

instalados = modelos_instalados()
if MODELO_LLM not in instalados and f"{MODELO_LLM}:latest" not in instalados:
    raise SystemExit(f"Falta el modelo {MODELO_LLM}. Descárgalo con:  ollama pull {MODELO_LLM}")

qc = cliente_qdrant()
if not qc.collection_exists(COLECCION) or qc.count(COLECCION).count == 0:
    print(f"La colección {COLECCION} no existe todavía: la creo ahora (lección 3)...")
    indexar(trocear_documentos(cargar_documentos()), coleccion=COLECCION, recrear=True)
print("Todo listo.")

# %% [markdown]
# ## 1. Citas: de `[1]` a la fuente real
#
# El prompt le pide al LLM que cite con números. Pero el número solo sirve si
# **nosotros** lo convertimos de vuelta en "archivo › sección". Para eso extraemos
# los números con una expresión regular. Ojo: los modelos escriben las citas de
# varias formas (`[1]`, `[1][3]`, `[1, 3]`), así que aceptamos todas.

# %%
from comun import buscar, responder


def extraer_citas(respuesta: str) -> list[int]:
    """Números citados entre corchetes, sin repetir y ordenados. '[2] y [1, 3]' -> [1, 2, 3]."""
    numeros = set()
    for grupo in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", respuesta):
        numeros.update(int(n) for n in grupo.split(","))
    return sorted(numeros)


print(extraer_citas("Cuesta $3.900 [1]. También hay leche de avena [2][4]."))
print(extraer_citas("Llama al servicio técnico [1, 3]."))
print(extraer_citas("Sin citas."))

# %%
pregunta = "¿Cuánto cuesta el Café Aurora y qué lleva?"
trozos = buscar(pregunta, k=4, coleccion=COLECCION)
respuesta = responder(pregunta, trozos, temperatura=0.1)
citas = extraer_citas(respuesta)

print(f"Pregunta: {pregunta}\nRespuesta: {respuesta}\n")
print("Fuentes citadas:")
for n in citas:
    if 1 <= n <= len(trozos):
        t = trozos[n - 1]
        print(f"  [{n}] {t['fuente']} › {t['seccion']}")
    else:
        print(f"  [{n}] ¡CITA INVÁLIDA! Solo había {len(trozos)} trozos en el contexto.")
if not citas:
    print("  (el modelo no citó nada: conviene avisar al usuario o reintentar)")

# %% [markdown]
# Mostrar las fuentes tiene dos ventajas: la persona puede **verificar** el dato
# (abrir el documento) y tú puedes **detectar** problemas, como una cita a un
# número que no existía (señal de que el modelo está inventando).
#
# ## 2. "No lo encuentro": dos defensas
#
# Hay dos tipos de preguntas sin respuesta en los documentos:
#
# ```
#   A) Fuera de dominio:  "¿Cuál es la capital de Francia?"
#      -> ningún trozo se parece: los scores son bajos.
#   B) Del tema, pero el dato no existe:  "¿Cuál es el teléfono de Técnica Andes?"
#      -> SÍ hay un trozo parecido (Servicio técnico), pero no trae el teléfono.
# ```
#
# **Defensa 1 · Umbral de score.** Si ni el mejor trozo se parece lo suficiente,
# ni siquiera llamamos al LLM. Es rápido, barato y no depende del modelo.
#
# **Defensa 2 · La regla del prompt.** Para el caso B el umbral no sirve (el score
# es alto), así que dependemos de que el LLM obedezca: *"Si la respuesta no está en
# el contexto, responde exactamente: No lo encuentro en los documentos."*
#
# Primero miremos los scores para elegir el umbral:

# %%
preguntas_prueba = [
    "¿Cuánto cuesta el Café Aurora?",
    "¿En qué fecha nació la empresa?",
    "¿Cuál es la capital de Francia?",
    "¿Quién ganó el mundial de 2014?",
    "¿Cuál es el teléfono de Técnica Andes?",
]
for p in preguntas_prueba:
    mejor = buscar(p, k=1, coleccion=COLECCION)[0]
    print(f"mejor score {mejor['score']:.3f}  {p:42s} -> {mejor['fuente']} › {mejor['seccion']}")

# %% [markdown]
# Con `bge-m3` y este corpus, las preguntas del tema suelen tener un mejor score
# por encima de ~0.44 y las de fuera del dominio quedan cerca de 0.30-0.33. Un
# umbral de **0.40** las separa. (Cada modelo de embeddings tiene su propia escala:
# si cambias de modelo, vuelve a medir.)

# %%
UMBRAL = 0.40
NO_LO_ENCUENTRO = "No lo encuentro en los documentos."


def rag_confiable(pregunta: str, k: int = 4) -> dict:
    trozos = buscar(pregunta, k=k, coleccion=COLECCION)
    if not trozos or trozos[0]["score"] < UMBRAL:
        return {"respuesta": NO_LO_ENCUENTRO, "trozos": trozos, "uso_llm": False}
    return {"respuesta": responder(pregunta, trozos, temperatura=0.1), "trozos": trozos, "uso_llm": True}


for p in ["¿Cuál es la capital de Francia?", "¿Cuál es el teléfono de Técnica Andes?",
          "¿Cuánto cuesta el estacionamiento en el local de Barrio Italia?"]:
    r = rag_confiable(p)
    quien = "el LLM (regla del prompt)" if r["uso_llm"] else "el umbral (sin llamar al LLM)"
    print(f"PREGUNTA: {p}\n  mejor score: {r['trozos'][0]['score']:.3f} -> decide {quien}")
    print(f"  RESPUESTA: {r['respuesta'].strip()}")
    print(f"  ¿Dijo 'no lo encuentro'? {'SÍ' if 'no lo encuentro' in r['respuesta'].lower() else 'NO (revísalo)'}\n")

# %% [markdown]
# Si alguna respuesta del caso B **no** dice "no lo encuentro", léela con atención.
# Pueden pasar dos cosas:
#
# - el modelo **inventa** el dato (por ejemplo, un teléfono): una alucinación con
#   contexto, porque el trozo era del tema y el modelo "rellenó" lo que faltaba;
# - el modelo **se va por las ramas** y responde otra cosa que sí estaba en el trozo
#   (el horario o el código de cliente en vez del teléfono).
#
# Ninguna de las dos responde lo que se preguntó. Por eso las dos defensas se
# combinan, y por eso la temperatura baja y un prompt claro importan tanto. Los
# modelos chicos (como el de este curso) fallan más en esto que los grandes.
#
# ## 3. Diagnóstico: ¿falló la recuperación o la generación?
#
# Cuando tu RAG responde mal, lo primero es saber **qué pieza** falló. La pregunta
# clave es una sola: **¿el dato correcto estaba en los trozos recuperados?**
#
# ```
#   ¿El dato correcto está en los trozos que recibió el LLM?
#    ├── NO  ─► fallo de RECUPERACIÓN
#    │          (chunking, k muy chico, filtro equivocado, embeddings)
#    └── SÍ  ─► ¿la respuesta usa bien ese dato?
#                ├── NO ─► fallo de GENERACIÓN
#                │          (prompt, temperatura, modelo, demasiado ruido)
#                └── SÍ ─► ¡todo bien!
# ```
#
# Es como un mesero que trae el plato equivocado: ¿la cocina preparó mal el plato
# (generación) o le entregaron el pedido equivocado (recuperación)? Arreglar la
# cocina no sirve si el pedido llega mal.

# %%
def diagnosticar(trozos: list[dict], respuesta: str, dato_en_trozo: str, hecho_en_respuesta: str) -> str:
    recuperacion_ok = any(dato_en_trozo.lower() in t["texto"].lower() for t in trozos)
    generacion_ok = hecho_en_respuesta.lower() in respuesta.lower()
    if not recuperacion_ok:
        return "fallo de RECUPERACIÓN (el dato no llegó al LLM)"
    if not generacion_ok:
        return "fallo de GENERACIÓN (el dato estaba, pero la respuesta no lo usa bien)"
    return "OK"


def mostrar(titulo: str, pregunta: str, trozos: list[dict], respuesta: str, dato: str, hecho: str):
    print(f"--- {titulo} ---")
    print(f"Pregunta: {pregunta}")
    print("Trozos:", ", ".join(f"{t['fuente']} › {t['seccion']} ({t['score']:.2f})" for t in trozos))
    print(f"Respuesta: {respuesta.strip()}")
    print(f"Diagnóstico: {diagnosticar(trozos, respuesta, dato, hecho)}\n")


# Caso 1: todo normal
p = "La máquina muestra el código E-47, ¿qué significa?"
t = buscar(p, k=4, coleccion=COLECCION)
mostrar("Caso 1 · pipeline normal", p, t, responder(p, t, temperatura=0.1), "caudalímetro", "caudalímetro")

# Caso 2: recuperación saboteada con un filtro equivocado (busca solo en el menú)
t = buscar(p, k=4, coleccion=COLECCION, fuente="menu.md")
mostrar("Caso 2 · filtro de fuente equivocado", p, t, responder(p, t, temperatura=0.1), "caudalímetro", "caudalímetro")

# Caso 3: generación fallida (simulada: así respondería un modelo que confunde dos códigos)
t = buscar(p, k=4, coleccion=COLECCION)
respuesta_mala = "El código E-47 indica presión de bomba sobre 11 bar; apaga la máquina [1]."
mostrar("Caso 3 · respuesta mala con buenos trozos (simulada)", p, t, respuesta_mala, "caudalímetro", "caudalímetro")

# %% [markdown]
# Fíjate en el **caso 2**: el LLM probablemente respondió "No lo encuentro en los
# documentos". ¡Hizo bien su trabajo! Con los trozos que recibió, era lo correcto.
# El culpable es la recuperación. Mirar solo la respuesta final te habría llevado
# a "arreglar el prompt", que no era el problema.
#
# Y en el **caso 3** el trozo correcto estaba en el contexto: cambiar el tamaño de
# los trozos no ayudaría. Habría que mejorar el prompt, bajar la temperatura,
# reducir el ruido (menos trozos irrelevantes) o usar un modelo más capaz.
#
# | Síntoma | Probable causa | Qué probar |
# |---|---|---|
# | El dato no aparece en el top-k | Recuperación | trozos con encabezado, otro tamaño, más solapamiento, subir k, revisar filtros |
# | El dato está pero la respuesta lo cambia | Generación | prompt más estricto, temperatura baja, menos ruido, otro modelo |
# | Inventa datos que no existen | Generación (prompt/umbral) | regla "no lo encuentro", umbral de score, verificar citas |
# | Responde "no lo encuentro" teniendo el dato en los documentos | Casi siempre recuperación | revisar qué trozos llegaron |
#
# En el **nivel 5** convertirás este diagnóstico en métricas automáticas sobre
# todo el set de evaluación.
#
# ## 4. Si haces esto → pasa esto: similitud ≠ verdad
#
# La búsqueda devuelve lo que **se parece** a la pregunta, no lo que es **verdad hoy**.
# Si en tu carpeta conviven la carta vieja y la nueva, las dos se parecen igual de
# bien a "¿cuánto cuesta el Café Aurora?". El buscador no sabe cuál está vigente.
#
# Lo probamos en una colección de prueba, `n4_prueba`, con todos los documentos
# actuales (`vigente=2026`, la temporada de la carta actual) más una **carta vieja**
# de la temporada 2023 con otros precios (`vigente=2023`, guardado en el payload).

# %%
from qdrant_client.models import FieldCondition, Filter, MatchValue

from comun import embed, trocear_documentos


def precio_viejo(m: re.Match) -> str:
    """$3.900 -> $3.200: la carta 2023 tenía todo $700 más barato."""
    valor = int(m.group(1).replace(".", "")) - 700
    return f"${valor:,}".replace(",", ".")


docs_actuales = cargar_documentos()
menu_actual = next(d for d in docs_actuales if d["fuente"] == "menu.md")
menu_2023 = {"fuente": "menu_2023.md",
             "texto": re.sub(r"\$(\d{1,2}\.\d{3})", precio_viejo, menu_actual["texto"]).replace("temporada 2026", "temporada 2023")}
trozos_prueba = ([{**t, "vigente": 2026} for t in trocear_documentos(docs_actuales)]
                 + [{**t, "vigente": 2023} for t in trocear_documentos([menu_2023])])
indexar(trozos_prueba, coleccion="n4_prueba", recrear=True)
print(f"n4_prueba: {qc.count('n4_prueba').count} trozos (actuales + carta 2023)")
print("Carta 2026:", next(l for l in menu_actual["texto"].splitlines() if "Aurora" in l)[-40:])
print("Carta 2023:", next(l for l in menu_2023["texto"].splitlines() if "Aurora" in l)[-40:])


def buscar_vigente(pregunta: str, k: int = 4, anio: int | None = None) -> list[dict]:
    filtro = Filter(must=[FieldCondition(key="vigente", match=MatchValue(value=anio))]) if anio else None
    puntos = qc.query_points("n4_prueba", query=embed(pregunta)[0].tolist(), limit=k,
                             query_filter=filtro, with_payload=True).points
    return [{**p.payload, "score": p.score} for p in puntos]


pregunta = "¿Cuánto cuesta el Café Aurora?"
for etiqueta, anio in [("SIN filtro", None), ("CON filtro vigente=2026", 2026)]:
    trozos_v = buscar_vigente(pregunta, anio=anio)
    print(f"\n--- {etiqueta} ---")
    for i, t in enumerate(trozos_v, start=1):
        print(f"  [{i}] {t['score']:.3f}  vigente={t['vigente']}  {t['fuente']} › {t['seccion']}")
    print("  RESPUESTA:", responder(pregunta, trozos_v, temperatura=0.1).strip())

# %% [markdown]
# Qué observar:
#
# - **Sin filtro**, los trozos de 2023 y 2026 tienen scores casi idénticos (medido:
#   0.710 contra 0.705; el texto es igual salvo los números). Cuál sale primero es
#   casi una moneda al aire, y el LLM recibe **dos precios** para la misma bebida. En
#   esta corrida respondió con los dos ("$3.900 en la temporada 2026 [1]… en 2023
#   costaba $3.200 [2]"), y pudo hacerlo solo porque el encabezado del trozo decía la
#   temporada. Si el documento viejo no dijera su año, el modelo no tendría cómo
#   saber cuál vale: podría darte el precio viejo con toda seguridad y con cita.
# - **Con el filtro `vigente=2026`** solo llega la carta actual y la respuesta es
#   simplemente "$3.900 [1]".
#
# La similitud mide **parecido de significado**, nada más. La vigencia, la autoría o
# la confianza de un documento hay que guardarlas en el **payload** y usarlas como
# filtro (o, mejor, sacar de la colección lo que ya no vale). Cuando actualices un
# documento, re-indéxalo con el **mismo id** (upsert) para reemplazar el viejo.
#
# ## 5. 🔎 Profundizar (opcional): ¿un LLM más grande responde mejor?
#
# Repetimos tres preguntas con el LLM del curso (`gemma3:4b`, 4 mil millones de
# parámetros) y con `llama3.1:8b` (el doble), **con el mismo contexto recuperado**.
# Ninguno de los dos conoce Nébula Café: en RAG eso no importa.

# %%
from comun import chat
from comun.rag import construir_mensajes

MODELO_GRANDE = "llama3.1:8b"
if any(m.startswith(MODELO_GRANDE) for m in instalados):
    preguntas_modelos = [
        ("¿Cuánto cuesta el Café Aurora?", "3.900"),
        ("La máquina muestra el código E-47, ¿qué significa?", "caudalímetro"),
        ("¿Cuál es el teléfono de Técnica Andes?", "no lo encuentro"),
    ]
    for p, esperado in preguntas_modelos:
        mensajes = construir_mensajes(p, buscar(p, k=4, coleccion=COLECCION))
        print(f"PREGUNTA: {p}   (debe contener: {esperado!r})")
        for modelo in (MODELO_LLM, MODELO_GRANDE):
            respuesta = chat(mensajes, modelo=modelo, temperatura=0.1).strip()
            ok = "SÍ" if esperado in respuesta.lower() else "NO"
            print(f"  {modelo:12s} ¿correcta? {ok:2s} | {respuesta[:150]}")
        print()
else:
    print(f"(Bloque saltado: {MODELO_GRANDE} no está instalado. Puedes probarlo con: ollama pull {MODELO_GRANDE})")

# %% [markdown]
# Qué observar:
#
# - En RAG el modelo **no necesita saber** los datos: necesita **leer** el contexto y
#   **obedecer** las reglas (usar solo el contexto, citar, decir "no lo encuentro").
# - En las dos preguntas directas (precio y E-47) **los dos modelos acertaron**: un
#   modelo chico con buen contexto basta.
# - La diferencia apareció en lo difícil: en la pregunta del teléfono (hay un trozo
#   del tema pero sin el dato), `gemma3:4b` se fue por las ramas y contestó el
#   horario y el código de cliente; `llama3.1:8b` **obedeció** la regla y dijo "No lo
#   encuentro en los documentos". Lo que mejoró no fue saber más, sino **leer y
#   obedecer** mejor. A cambio, el modelo grande usa casi el doble de VRAM
#   (≈ 5,3 GB contra ≈ 2,9 GB) y es más lento.
# - Si tu RAG falla por generación (lección 5, sección 3), cambiar de modelo es una
#   opción; si falla por recuperación, un modelo más grande no arregla nada.
#
# ## 🧪 Experimenta
#
# 1. Cambia `UMBRAL` a `0.60`. ¿Qué preguntas legítimas empiezan a recibir
#    "no lo encuentro"? (Un umbral muy alto también es un error.)
# 2. Haz el caso 2 con `k=1` en vez de un filtro: pregunta "¿Qué código de cliente
#    doy al llamar al soporte técnico?" y mira si el trozo de Servicio técnico
#    queda dentro.
# 3. Prueba `rag_confiable` con una pregunta tuya que esté **a medias** en los
#    documentos (por ejemplo, el precio del Café Aurora con leche de almendra).
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué un umbral de score no basta para el caso "del tema, pero el dato no existe"?
# 2. Tu RAG responde "No lo encuentro" a una pregunta cuya respuesta sí está en los
#    documentos. ¿Qué miras primero?
# 3. El trozo correcto llegó en la posición [1] y aun así la respuesta tiene la
#    cifra equivocada. ¿Recuperación o generación?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque el trozo recuperado sí es del tema y tiene un score alto; el problema es
#    que no contiene el dato. Ahí depende de la regla del prompt.
# 2. Los trozos recuperados: casi siempre el dato no llegó al LLM (recuperación).
# 3. Generación: el dato estaba en el contexto y el modelo no lo usó bien.
#
# </details>
