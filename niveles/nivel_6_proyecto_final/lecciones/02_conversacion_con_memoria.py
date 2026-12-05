# %% [markdown]
# # Lección 2 · Conversación con memoria: reformular preguntas de seguimiento
#
# **Objetivo:** entender por qué "¿y qué ingredientes lleva?" rompe la búsqueda,
# y arreglarlo pidiéndole al LLM una **pregunta autónoma** antes de buscar.
#
# **Tiempo estimado:** 45 minutos.
#
# **Necesitas encendido:** Ollama (`bge-m3` + LLM del curso) y Qdrant.
#
# Colección: `n6_conversacion`.

# %%
from comun import (
    MODELO_EMBEDDINGS,
    MODELO_LLM,
    buscar,
    cargar_documentos,
    chat,
    cliente_qdrant,
    indexar,
    modelos_instalados,
    responder,
    trocear_documentos,
)

COLECCION_LECCION = "n6_conversacion"


def comprobar_servicios():
    try:
        modelos = modelos_instalados()
    except Exception:
        raise SystemExit("❌ No encuentro Ollama. Ábrelo (o ejecuta `ollama serve`) y vuelve a intentarlo.")
    nombres = set(modelos) | {m.removesuffix(":latest") for m in modelos}
    for modelo in (MODELO_EMBEDDINGS, MODELO_LLM):
        if modelo not in nombres:
            raise SystemExit(f"❌ Falta el modelo {modelo}. Descárgalo con: ollama pull {modelo}")
    try:
        cliente_qdrant().get_collections()
    except Exception:
        raise SystemExit("❌ No encuentro Qdrant. Ejecuta `docker compose up -d` en la carpeta del curso.")


comprobar_servicios()
qc = cliente_qdrant()
if not qc.collection_exists(COLECCION_LECCION) or qc.count(COLECCION_LECCION).count == 0:
    n = indexar(trocear_documentos(cargar_documentos()), COLECCION_LECCION)
    print(f"Indexé {n} trozos de Nébula Café en '{COLECCION_LECCION}'.")
else:
    print(f"La colección '{COLECCION_LECCION}' ya tiene {qc.count(COLECCION_LECCION).count} trozos.")

# %% [markdown]
# ## El historial es solo una lista
#
# En un chat, la memoria es una lista de mensajes con el mismo formato que ya usas con `chat()`:
# `{"role": "user" | "assistant", "content": "..."}`. Lo más antiguo va primero.

# %%
historial = [
    {"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
    {"role": "assistant", "content": "El Café Aurora cuesta $3.900 [1]."},
]
seguimiento = "¿Y qué ingredientes lleva?"

for m in historial:
    print(f"{m['role']:>9}: {m['content']}")
print(f"{'user':>9}: {seguimiento}   ← pregunta de seguimiento")

# %% [markdown]
# ## El problema: el buscador no ve el historial
#
# Buscamos con la pregunta de seguimiento **tal cual** y con la versión que se entiende sola.
# El Café Aurora lleva "cardamomo": veamos en qué caso aparece ese dato entre los 3 primeros trozos.


# %%
def mostrar_busqueda(pregunta: str, dato: str = "cardamomo", k: int = 3) -> bool:
    resultados = buscar(pregunta, k=k, coleccion=COLECCION_LECCION)
    print(f"\n🔎 Buscando: {pregunta!r}")
    for i, t in enumerate(resultados, start=1):
        marca = "✅" if dato.lower() in t["texto"].lower() else "  "
        print(f"  {marca} [{i}] {t['fuente']} › {t['seccion']} (score {t['score']:.3f})")
    encontrado = any(dato.lower() in t["texto"].lower() for t in resultados)
    print("  → ¿Está el dato?", "sí" if encontrado else "NO")
    return encontrado


mostrar_busqueda(seguimiento)
mostrar_busqueda("¿Qué ingredientes lleva el Café Aurora?")
print("\n👉 Sin la palabra 'Aurora', el embedding de la pregunta no sabe de qué bebida hablas.")
print("   Puede que aun así aparezca el trozo correcto (los trozos son grandes), pero el score")
print("   es más bajo y compite con otros: es cuestión de suerte, no de diseño.")

# %% [markdown]
# ## Intento ingenuo: pegar la pregunta anterior
#
# Una idea rápida: buscar con `pregunta_anterior + pregunta_nueva`. A veces funciona,
# pero mezcla dos temas y falla cuando la conversación cambia de tema
# (si ahora preguntas "¿hay wifi?", la búsqueda seguiría arrastrando "Café Aurora").

# %%
pegada = historial[-2]["content"] + " " + seguimiento
mostrar_busqueda(pegada)
mostrar_busqueda("¿Cuánto cuesta el Café Aurora? ¿Hay wifi gratis?", dato="Nebula-Clientes")

# %% [markdown]
# ## La solución: pedir una pregunta autónoma
#
# Le damos al LLM el historial reciente y le pedimos **solo reescribir**, no responder.
# Claves del prompt:
#
# - Decir explícitamente **"NO respondas"** (los modelos pequeños tienden a contestar).
# - Dar **un ejemplo** resuelto (*few-shot*). Con `gemma3:4b` esto marca la diferencia: sin ejemplo,
#   muchas veces devuelve la pregunta sin cambios. El ejemplo es de **otro tema** (una biblioteca)
#   para que el modelo copie la *forma*, no los datos.
# - Usar solo los **últimos turnos** (aquí 3): más historial = más confusión y más tokens.
# - **Temperatura 0**: queremos la reescritura más predecible.
# - Si no hay historial, ni llamamos al LLM (ahorramos tiempo).

# %%
SISTEMA_REFORMULAR = """Reescribes preguntas de seguimiento para que se entiendan solas, sin leer la conversación.
Agrega a la pregunta el tema concreto del que se viene hablando en el historial (producto, código, lugar, persona).
Si la pregunta trata de un tema nuevo que no aparece en el historial, devuélvela igual.
NO respondas la pregunta. Devuelve SOLO la pregunta reescrita, en una línea, en español.

Ejemplo:
HISTORIAL:
Usuario: ¿A qué hora abre la biblioteca central?
Asistente: Abre a las 9:00.
PREGUNTA DE SEGUIMIENTO: ¿y los sábados?
PREGUNTA AUTÓNOMA: ¿A qué hora abre la biblioteca central los sábados?"""


def mensajes_reformulacion(historial: list[dict], pregunta: str, max_turnos: int = 3) -> list[dict]:
    if not historial:
        return []
    lineas = []
    for m in historial[-2 * max_turnos :]:  # cada turno = pregunta + respuesta = 2 mensajes
        quien = "Usuario" if m["role"] == "user" else "Asistente"
        lineas.append(f"{quien}: {m['content']}")
    contenido = "HISTORIAL:\n" + "\n".join(lineas) + f"\n\nPREGUNTA DE SEGUIMIENTO: {pregunta}\n\nPREGUNTA AUTÓNOMA:"
    return [{"role": "system", "content": SISTEMA_REFORMULAR}, {"role": "user", "content": contenido}]


def reformular(historial: list[dict], pregunta: str) -> str:
    mensajes = mensajes_reformulacion(historial, pregunta)
    if not mensajes:
        return pregunta
    texto = chat(mensajes, temperatura=0.0)
    # Los modelos pequeños a veces agregan comillas o varias líneas: nos quedamos con la primera útil.
    for linea in texto.strip().splitlines():
        linea = linea.strip().strip('"“”«»*').strip()
        if linea:
            return linea.removeprefix("PREGUNTA AUTÓNOMA:").strip()
    return pregunta


print("Esto es lo que recibe el LLM:\n")
print(mensajes_reformulacion(historial, seguimiento)[1]["content"])

autonoma = reformular(historial, seguimiento)
print("\n✨ Pregunta autónoma:", autonoma)
mostrar_busqueda(autonoma)

# %% [markdown]
# ## Un turno completo de conversación
#
# Juntamos todo en una función `turno()`:
#
# ```
#  pregunta ──▶ reformular(historial) ──▶ buscar ──▶ responder ──▶ guardar en historial
# ```
#
# Ojo con un detalle: al historial guardamos la pregunta **original** del usuario
# (es lo que dijo), pero buscamos con la **autónoma**.


# %%
def turno(historial: list[dict], pregunta: str, k: int = 4) -> str:
    autonoma = reformular(historial, pregunta)
    trozos = buscar(autonoma, k=k, coleccion=COLECCION_LECCION)
    respuesta = responder(autonoma, trozos, temperatura=0.0).strip()
    historial.append({"role": "user", "content": pregunta})
    historial.append({"role": "assistant", "content": respuesta})
    print(f"\n🧑 {pregunta}")
    if autonoma != pregunta:
        print(f"   (buscado como: {autonoma})")
    print(f"🤖 {respuesta}")
    print("   fuentes:", ", ".join(f"{t['fuente']}›{t['seccion']}" for t in trozos[:2]), "...")
    return respuesta


conversacion: list[dict] = []
turno(conversacion, "¿Cuánto cuesta el Café Aurora?")
turno(conversacion, "¿Y qué ingredientes lleva?")
turno(conversacion, "¿Cuánto cobran extra si lo pido con leche de almendra?")

# %% [markdown]
# ## ¿Cuánta memoria es suficiente?
#
# Cada mensaje del historial son tokens que el modelo debe leer. Veamos cuántos
# caracteres le mandaríamos al reformulador con distintas ventanas de memoria
# en una conversación larga de 10 turnos.

# %%
larga = []
for i in range(10):
    larga.append({"role": "user", "content": f"Pregunta número {i} sobre el menú de Nébula Café"})
    larga.append({"role": "assistant", "content": "Respuesta de ejemplo con varios datos del menú y sus precios. " * 3})

for turnos in (1, 3, 10):
    mensajes = mensajes_reformulacion(larga, "¿y el más barato?", max_turnos=turnos)
    print(f"max_turnos={turnos:>2} → {len(mensajes[1]['content']):>5} caracteres enviados al reformulador")
print("👉 Con 2-3 turnos sueles tener el contexto necesario sin llenar la ventana del modelo pequeño.")
print("   Esto mismo está en app/logica.py (mensajes_reformulacion y reformular).")

# %% [markdown]
# ## Tres estrategias de memoria en una conversación de 12 turnos
#
# Hasta aquí usamos "los últimos 3 turnos". Pero hay más formas de darle memoria al chat.
# Comparemos las **tres clásicas** en la MISMA conversación de 12 turnos:
#
# | Estrategia | Qué le mandamos al reformulador | Idea |
# |---|---|---|
# | **Historial completo** | todos los mensajes anteriores | "no olvidar nada" |
# | **Últimos 2 turnos** | solo los 4 mensajes más recientes (ventana deslizante) | "solo lo reciente" |
# | **Resumen acumulado** | un resumen corto que el LLM actualiza después de cada turno | "apuntes en vez de grabación" |
#
# La conversación tiene preguntas de seguimiento **cercanas** ("¿y qué ingredientes lleva?", que mira 1 turno atrás)
# y **lejanas** ("volviendo a la primera bebida que te pregunté…", que mira 10 turnos atrás).
# Las respuestas del asistente están escritas de antemano (largas, como las de un RAG con fuentes) para que
# las tres estrategias reciban exactamente la misma conversación.
#
# **Ventana de contexto (`num_ctx`)**: es el máximo de tokens que el modelo puede leer de una vez.
# Para ver el problema en solo 12 turnos usamos una ventana pequeña de **2048 tokens** (es el mínimo que acepta
# Ollama 0.34: si pides 1024, carga el modelo con 2048 igual). Por defecto usa 4096: con ella, en esta
# conversación, el problema aparecería hacia el turno 20.
#
# Medimos, turno a turno: **tokens** que lee el modelo, **latencia** y si la pregunta autónoma
# **resolvió bien el seguimiento** (contiene la palabra clave esperada, por ejemplo "Aurora").
#
# ⏱️ Esta celda hace ~48 llamadas cortas al LLM: tarda 1-2 minutos.

# %%
import time
import unicodedata

from comun.llm import cliente_ollama

NUM_CTX = 2048  # ventana pequeña a propósito (Ollama usa 4096 por defecto y no acepta menos de 2048)


def sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(c) != "Mn")


def llamar(mensajes: list[dict]) -> tuple[str, int, float]:
    """Llama al LLM y devuelve (texto, tokens que leyó, segundos). Ollama informa los tokens en prompt_eval_count."""
    t0 = time.perf_counter()
    r = cliente_ollama.chat(model=MODELO_LLM, messages=mensajes,
                            options={"temperature": 0.0, "num_ctx": NUM_CTX, "num_predict": 80})
    return r.message.content, r.prompt_eval_count or 0, time.perf_counter() - t0


def primera_linea(texto: str, por_defecto: str) -> str:
    for linea in texto.strip().splitlines():
        linea = linea.strip().strip('"“”«»*').strip()
        if linea:
            return linea.removeprefix("PREGUNTA AUTÓNOMA:").strip()
    return por_defecto


def con_fuentes(respuesta: str, fuentes: list[tuple]) -> str:
    """Las respuestas de un chat RAG suelen guardar también sus fuentes: eso también ocupa tokens del historial."""
    return respuesta + "\nFuentes: " + " · ".join(f"[{i}] {f} › {sec} (score {sc:.2f})"
                                                for i, (f, sec, sc) in enumerate(fuentes, start=1))


# (pregunta del usuario, palabras clave que debería tener la pregunta autónoma o None si no es seguimiento,
#  respuesta guardada en el historial, [fuentes mostradas con esa respuesta])
CONVERSACION_12 = [
    ("¿Cuánto cuesta el Café Aurora?", None,
     "El Café Aurora cuesta $3.900 [1]. Es la bebida más vendida de Nébula Café y forma parte de las bebidas de autor. "
     "Los precios de la carta están en pesos chilenos, con IVA incluido, y son válidos en todos los locales de la cadena. "
     "Para que puedas comparar, las otras bebidas de autor cuestan: Eclipse $3.600, Polvo de Estrellas $3.700 y Agujero "
     "Negro $3.200 [1]. Entre los cafés clásicos, el más caro es el flat white ($3.100) y el más barato el espresso "
     "($1.800) [2]. Si quieres, te cuento sus ingredientes, las opciones de leche vegetal o cómo acumular órbitas del "
     "programa de fidelidad con cada compra.",
     [('menu.md', 'Bebidas de autor', 0.71), ('menu.md', 'Cafés clásicos', 0.59), ('preguntas_frecuentes.md', '¿Cómo funciona el programa de fidelidad?', 0.48)]),
    ("¿Y qué ingredientes lleva?", ["aurora"],
     "El Café Aurora lleva espresso, leche de avena, cardamomo y miel de ulmo [1]. El espresso es la base de café; la "
     "leche de avena le da cuerpo y cremosidad; el cardamomo aporta un aroma especiado y la miel de ulmo, una miel del sur "
     "de Chile, le da un dulzor suave. Como la receta usa leche de avena, no lleva leche de vaca. Ten en cuenta la sección "
     "de alérgenos del menú: todas las bebidas pueden contener trazas de frutos secos porque se usa la misma lanza de vapor "
     "para la leche de almendra [2]. Si tienes una alergia severa, conviene avisar al barista antes de pedir.",
     [('menu.md', 'Bebidas de autor', 0.63), ('menu.md', 'Alérgenos', 0.55), ('menu.md', 'Leches vegetales y extras', 0.53)]),
    ("¿Se puede pedir con otra leche?", ["aurora"],
     "Sí. Según la sección de leches vegetales y extras, puedes cambiar la leche: la de avena, almendra o coco tienen un "
     "costo de $400 adicionales, y la leche sin lactosa no tiene costo adicional [1]. También puedes agregar un shot extra "
     "de espresso por $700 o jarabe de vainilla o caramelo por $500 [1]. Ten en cuenta que el sabor cambia un poco según "
     "la leche: la de coco le da un toque tropical y la de almendra lo deja más dulce. Si cambias a leche de almendra, "
     "recuerda que la lanza de vapor es compartida, así que las trazas de frutos secos aplican a todas las bebidas [2].",
     [('menu.md', 'Leches vegetales y extras', 0.66), ('menu.md', 'Alérgenos', 0.51), ('menu.md', 'Bebidas de autor', 0.5)]),
    ("¿Cuánto cuesta el Eclipse?", None,
     "El Eclipse cuesta $3.600 [1]. Es un cold brew con agua tónica y piel de naranja, servido con hielo, y es una de las "
     "cuatro bebidas de autor de la carta, junto con el Café Aurora ($3.900), el Polvo de Estrellas ($3.700) y el Agujero "
     "Negro ($3.200) [1]. Es una buena opción para los días de calor porque se sirve frío. Como todas las bebidas, puede "
     "contener trazas de frutos secos [2]. Si lo pides junto con comida, el Sándwich Saturno cuesta $5.400 y el Kuchen de "
     "murta $3.300 [1]. Todos los precios incluyen IVA y son iguales en todos los locales.",
     [('menu.md', 'Bebidas de autor', 0.69), ('menu.md', 'Alérgenos', 0.47), ('menu.md', 'Comida', 0.45)]),
    ("¿Y ese lleva cafeína?", ["eclipse"],
     "Sí, el Eclipse lleva cafeína: su base es cold brew, que es café extraído en frío [1]. Si buscas algo sin cafeína, la "
     "carta tiene una sección especial: chocolate caliente de la casa ($2.800), té de hierbas de manzanilla, menta o rooibos "
     "($2.000), y además cualquier bebida clásica puede prepararse descafeinada sin costo adicional [1]. Las bebidas de autor "
     "como el Eclipse no aparecen en la lista de opciones descafeinadas, así que lo mejor es preguntarle al barista. Si "
     "quieres algo frío y sin cafeína, un té de hierbas con hielo puede ser una alternativa.",
     [('menu.md', 'Sin cafeína', 0.64), ('menu.md', 'Bebidas de autor', 0.58), ('menu.md', 'Cafés clásicos', 0.46)]),
    ("La máquina marca el error E-47, ¿qué significa?", None,
     "El error E-47 de la máquina Vesta 3000 significa un fallo del caudalímetro del grupo 2 [1]. El caudalímetro mide "
     "cuánta agua pasa por el grupo; si falla, ese grupo no puede dosificar bien los cafés. Según el manual, puedes seguir "
     "trabajando solo con el grupo 1 y debes llamar al servicio técnico [1]. Para comparar, otros códigos son distintos: "
     "E-12 es temperatura de caldera baja, E-21 nivel de agua insuficiente, E-34 presión de bomba sobre 11 bar y E-58 "
     "bloqueo por falta de mantenimiento [1]. No intentes desarmar el grupo 2 por tu cuenta.",
     [('maquina_vesta_3000.md', 'Códigos de error', 0.74), ('maquina_vesta_3000.md', 'Servicio técnico', 0.52), ('maquina_vesta_3000.md', 'Limpieza diaria', 0.41)]),
    ("¿A quién llamo para eso?", ["e-47", "e47", "caudalimetro", "maquina", "vesta"],
     "Para el error E-47 tienes que llamar al servicio técnico, que es \"Técnica Andes\" [1]. Su horario de atención es de "
     "lunes a sábado de 8:00 a 20:00 [1]. Cuando llames, ten a mano el código de cliente y el número de serie que aparece en "
     "la placa trasera de la máquina [1]. Mientras llega el técnico, sigue trabajando solo con el grupo 1, como indica el "
     "manual. Si el problema ocurre un domingo o fuera de horario, deja el grupo 2 sin usar y avisa a la persona encargada "
     "del local para que coordine la visita el día hábil siguiente.",
     [('maquina_vesta_3000.md', 'Servicio técnico', 0.68), ('maquina_vesta_3000.md', 'Códigos de error', 0.61), ('politicas_empleados.md', 'Ausencias y licencias', 0.39)]),
    ("¿Y qué código de cliente doy?", ["tecnic", "soporte", "andes", "e-47", "maquina", "vesta"],
     "Al llamar a Técnica Andes debes indicar el código de cliente NB-2207, junto con el número de serie que aparece en la "
     "placa trasera de la máquina Vesta 3000 [1]. Con esos dos datos el servicio técnico identifica a Nébula Café y el "
     "equipo exacto que hay que revisar. Recuerda que todas las sucursales usan la Vesta 3000 de dos grupos [1], así que "
     "el número de serie es lo que distingue tu máquina de las de otros locales. El horario para llamar es de lunes a "
     "sábado de 8:00 a 20:00. Anota la fecha de la llamada para hacer seguimiento.",
     [('maquina_vesta_3000.md', 'Servicio técnico', 0.72), ('maquina_vesta_3000.md', 'Códigos de error', 0.5), ('historia.md', 'Expansión', 0.37)]),
    ("¿Cuántos días de vacaciones tengo al año?", None,
     "Cada persona tiene 15 días hábiles de vacaciones al año, más 1 día extra por cada 3 años de antigüedad [1]. Por "
     "ejemplo, con 6 años en la empresa tendrías 17 días hábiles, y con 9 años tendrías 18. Las vacaciones se solicitan en "
     "la app interna Constelación [1]. Hay una restricción importante: no se pueden tomar vacaciones entre el 15 y el 31 "
     "de diciembre, que es la temporada más alta del año [1]. Si tienes dudas sobre tu antigüedad exacta, la persona "
     "encargada del local puede revisarla contigo antes de que hagas la solicitud.",
     [('politicas_empleados.md', 'Vacaciones', 0.75), ('politicas_empleados.md', 'Turnos', 0.49), ('politicas_empleados.md', 'Ausencias y licencias', 0.45)]),
    ("¿Y con cuánta anticipación las pido?", ["vacacion"],
     "Las vacaciones se solicitan con 30 días de anticipación en la app Constelación [1]. Si las pides con menos tiempo, "
     "es probable que no se puedan aprobar, sobre todo cerca de diciembre, cuando además rige la restricción del 15 al 31 "
     "de diciembre [1]. No confundas este plazo con el de los cambios de turno entre compañeros, que se piden con al menos "
     "48 horas de anticipación y también en Constelación, con aprobación de la persona encargada del local [1]. Las "
     "ausencias imprevistas se avisan con al menos 2 horas de anticipación [1].",
     [('politicas_empleados.md', 'Vacaciones', 0.7), ('politicas_empleados.md', 'Turnos', 0.58), ('politicas_empleados.md', 'Ausencias y licencias', 0.52)]),
    ("Volviendo a la primera bebida que te pregunté, ¿lleva frutos secos?", ["aurora"],
     "Entre sus ingredientes no hay frutos secos, pero todas las bebidas pueden contener trazas [1]."),
    ("¿Y cuánto costaba la segunda bebida que te pregunté?", ["eclipse"],
     "La segunda bebida por la que preguntaste costaba $3.600 [1]."),
]


def texto_historial(mensajes: list[dict]) -> str:
    return "\n".join(f"{'Usuario' if m['role'] == 'user' else 'Asistente'}: {m['content']}" for m in mensajes)


def mensajes_con_memoria(memoria: str, pregunta: str, etiqueta: str = "HISTORIAL") -> list[dict]:
    contenido = f"{etiqueta}:\n{memoria}\n\nPREGUNTA DE SEGUIMIENTO: {pregunta}\n\nPREGUNTA AUTÓNOMA:"
    return [{"role": "system", "content": SISTEMA_REFORMULAR}, {"role": "user", "content": contenido}]


SISTEMA_RESUMEN = """Actualizas el resumen de una conversación entre un usuario y el asistente de Nébula Café.
Escribe un resumen de máximo 60 palabras que conserve los nombres de productos, códigos y números,
y el ORDEN en que se preguntaron las cosas. Devuelve solo el resumen."""


def correr_estrategia(nombre: str) -> list[dict]:
    historial, resumen, filas = [], "", []
    for n, (pregunta, claves, respuesta, *fuentes) in enumerate(CONVERSACION_12, start=1):
        if fuentes:
            respuesta = con_fuentes(respuesta, fuentes[0])
        extra = 0.0
        if not historial:
            autonoma, tokens, segundos = pregunta, 0, 0.0  # primera pregunta: no hay nada que reformular
        else:
            if nombre == "completo":
                mensajes = mensajes_con_memoria(texto_historial(historial), pregunta)
            elif nombre == "ultimos_2":
                mensajes = mensajes_con_memoria(texto_historial(historial[-4:]), pregunta)
            else:
                mensajes = mensajes_con_memoria(resumen, pregunta, "RESUMEN DE LA CONVERSACIÓN")
            texto, tokens, segundos = llamar(mensajes)
            autonoma = primera_linea(texto, pregunta)
        historial += [{"role": "user", "content": pregunta}, {"role": "assistant", "content": respuesta}]
        if nombre == "resumen":  # después de cada turno, el LLM reescribe sus "apuntes"
            texto, _, extra = llamar([{"role": "system", "content": SISTEMA_RESUMEN},
                                      {"role": "user", "content": f"RESUMEN ANTERIOR:\n{resumen or '(vacío)'}\n\n"
                                                                  f"ÚLTIMO TURNO:\n{texto_historial(historial[-2:])}"}])
            resumen = texto.strip()
        # Bien resuelto = es una PREGUNTA (no una respuesta) y menciona el tema correcto
        bien = None if claves is None else ("?" in autonoma and any(c in sin_tildes(autonoma) for c in claves))
        caracteres = sum(len(m["content"]) for m in mensajes) if n > 1 else 0
        filas.append({"turno": n, "tokens": tokens, "caracteres": caracteres, "segundos": segundos,
                      "extra_resumen": extra, "bien": bien, "autonoma": autonoma})
    return filas


# Calentamos el modelo con esta ventana (cambiar num_ctx obliga a Ollama a recargar el modelo: tarda unos segundos)
llamar([{"role": "user", "content": "Responde solo: ok"}])

estrategias = {"completo": "Historial completo", "ultimos_2": "Últimos 2 turnos", "resumen": "Resumen acumulado"}
medicion = {clave: correr_estrategia(clave) for clave in estrategias}

# %% [markdown]
# ### Tabla turno a turno
#
# Cómo detectar que te pasaste de la ventana: los **caracteres** que enviamos siguen creciendo,
# pero los **tokens** que el modelo dice haber leído (`prompt_eval_count`) dejan de crecer o **caen de golpe**:
# Ollama **recortó** el principio del texto sin avisar. Estimamos los tokens con la proporción
# caracteres/token de los primeros turnos y avisamos cuando la estimación supera `NUM_CTX`.

# %%
for clave, nombre in estrategias.items():
    filas = medicion[clave]
    medibles = [f for f in filas[1:4] if f["tokens"]]
    chars_por_token = sum(f["caracteres"] for f in medibles) / max(1, sum(f["tokens"] for f in medibles))
    print(f"\n=== {nombre} === (≈ {chars_por_token:.1f} caracteres por token)")
    print(f"{'turno':>5} {'caract.':>8} {'tokens est.':>11} {'tokens leídos':>13} {'seg':>6}  seguimiento  pregunta autónoma")
    for f in filas:
        estimado = round(f["caracteres"] / chars_por_token) if f["caracteres"] else 0
        aviso = " ⚠️ supera num_ctx: Ollama recorta el inicio" if estimado > NUM_CTX else ""
        marca = {None: "     -     ", True: "    ✅     ", False: "    ❌     "}[f["bien"]]
        print(f"{f['turno']:>5} {f['caracteres']:>8} {estimado:>11} {f['tokens']:>13} {f['segundos'] + f['extra_resumen']:>6.2f}"
              f"  {marca}  {f['autonoma'][:70]}{aviso}")
        f["estimado"] = estimado

import statistics

print("\nResumen (latencia: usamos la MEDIANA porque un turno suelto de 10-20 s suele ser Ollama recargando el modelo):")
print(f"{'estrategia':<20}{'seguimientos bien':>18}{'tokens máx.':>12}{'turnos recortados':>19}{'latencia mediana':>18}")
for clave, nombre in estrategias.items():
    filas = medicion[clave]
    seg = [f for f in filas if f["bien"] is not None]
    lat = [f["segundos"] + f["extra_resumen"] for f in filas[1:]]
    recortados = sum(1 for f in filas if f["estimado"] > NUM_CTX)
    print(f"{nombre:<20}{sum(f['bien'] for f in seg):>13} de {len(seg)}{max(f['estimado'] for f in filas):>12}"
          f"{recortados:>19}{statistics.median(lat):>16.2f} s")

# %% [markdown]
# ### Antes y después en un gráfico
#
# A la izquierda, los tokens estimados por turno (la línea punteada es `num_ctx`).
# A la derecha, la latencia por turno (en "resumen" sumamos la llamada extra que actualiza los apuntes).

# %%
import matplotlib.pyplot as plt

from comun.config import DIR_SALIDAS

DIR_SALIDAS.mkdir(exist_ok=True)

fig, (eje1, eje2) = plt.subplots(1, 2, figsize=(11, 4))
for clave, nombre in estrategias.items():
    filas = medicion[clave]
    turnos = [f["turno"] for f in filas]
    eje1.plot(turnos, [f["estimado"] for f in filas], marker="o", label=nombre)
    eje2.plot(turnos[1:], [f["segundos"] + f["extra_resumen"] for f in filas[1:]], marker="o", label=nombre)
eje1.axhline(NUM_CTX, color="red", linestyle="--", label=f"num_ctx = {NUM_CTX}")
eje1.set_title("Tokens que habría que leer por turno")
eje1.set_xlabel("turno")
eje1.legend(fontsize=8)
eje2.set_title("Latencia por turno (s)")
eje2.set_xlabel("turno")
eje2.legend(fontsize=8)
plt.tight_layout()
ruta_memoria = DIR_SALIDAS / "n6_estrategias_memoria.png"
plt.savefig(ruta_memoria, dpi=110)
plt.show()
print("Gráfico guardado en", ruta_memoria)

# %% [markdown]
# ### ¿Qué pierde cada estrategia?
#
# - **Historial completo**: no olvida nada… hasta que se pasa de `num_ctx`. Ahí Ollama recorta **el principio**
#   sin avisar: en mi PC, en el turno 9 los tokens leídos cayeron de 1860 a **1027** (se quedó con la mitad final
#   de la ventana). Se perdió hasta el prompt de sistema con la instrucción "NO respondas", así que el modelo
#   empezó a **contestar e inventar** ("el Café Revive costaba 3.50€") en vez de reformular.
# - **Últimos 2 turnos**: tokens planos y baratos, pero **olvida todo lo lejano**: "la primera bebida que te pregunté"
#   ya no está en su ventana.
# - **Resumen acumulado**: tokens planos y recuerda temas lejanos, pero **pierde detalles** (un número, un código,
#   el orden exacto) si el resumen no los conservó, y cuesta **una llamada extra al LLM por turno**.
#
# En la práctica se combinan: **resumen + últimos 2 turnos literales**. La app del curso usa solo "últimos 3 turnos"
# porque es simple y suficiente para seguimientos cercanos. Mira tu tabla: ¿en qué turnos falló cada una?

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Agrega un cuarto turno que **cambie de tema**: `turno(conversacion, "¿Hay wifi en los locales?")`. ¿La reformulación lo deja igual o le "pega" el tema anterior? (Los modelos pequeños a veces lo hacen: es una limitación real que conviene medir.)
# 2. Prueba una conversación sobre la máquina: `turno(conversacion, "¿Qué significa el error E-47?")` y luego `turno(conversacion, "¿Y a quién tengo que llamar?")`.
# 3. Borra el bloque "Ejemplo:" de `SISTEMA_REFORMULAR` y repite la conversación del punto 2. ¿Sigue reformulando bien?
# 4. Quita la frase "NO respondas la pregunta" de `SISTEMA_REFORMULAR` y vuelve a probar. ¿El modelo empieza a contestar en vez de reescribir?
# 5. Cambia `max_turnos` a 1 en `mensajes_reformulacion` y haz una pregunta que dependa de algo dicho dos turnos atrás.
# 6. En la comparación de 12 turnos, agrega la estrategia "resumen + últimos 2 turnos" (pásale al reformulador las dos cosas). ¿Resuelve las referencias lejanas sin pasarse de `num_ctx`?
# 7. Cambia `NUM_CTX` a 4096: ¿desaparecen los avisos de recorte? ¿Cuánto sube la latencia del historial completo?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué la pregunta "¿Y qué ingredientes lleva?" puede fallar en la búsqueda aunque el LLM "tenga" el historial?
# 2. ¿Qué guardas en el historial: la pregunta original o la autónoma? ¿Por qué?
# 3. Nombra dos razones para limitar el historial a los últimos turnos.
#
# <details><summary>Respuestas</summary>
#
# 1. Porque la búsqueda se hace con el embedding de esa frase sola, que no menciona "Aurora". El historial no entra al buscador a menos que reformulemos.
# 2. La original: es lo que la persona dijo y lo que se muestra en el chat. La autónoma solo se usa para buscar (y conviene mostrarla en las fuentes para depurar).
# 3. Menos tokens (más rápido y cabe en la ventana de contexto) y menos confusión para el modelo pequeño, que puede mezclar temas viejos.
#
# </details>
