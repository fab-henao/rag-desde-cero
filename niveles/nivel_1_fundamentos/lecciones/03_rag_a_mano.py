# %% [markdown]
# # Lección 3 · RAG a mano: el examen a libro abierto
#
# **Objetivo:** hacer tu primer RAG "artesanal". Tú elegirás el documento correcto, lo pegarás en el prompt
# y verás cómo el modelo pasa de inventar a responder bien. Luego descubrirás por qué elegir el documento a
# mano **no escala**.
#
# **Tiempo estimado:** 50 minutos (más el bloque opcional 🔎).
#
# **Qué necesitas encendido:** Ollama con el modelo de lenguaje del curso (`MODELO_LLM`).
#
# Recuerda la analogía: en un examen a libro abierto no te aprendes el libro de memoria; buscas la página
# correcta, la lees y respondes. RAG es eso:
#
# ```
#   1. RECUPERAR  → encontrar el texto útil        (hoy: lo eliges TÚ)
#   2. AUMENTAR   → pegarlo en el prompt            (hoy: con un f-string)
#   3. GENERAR    → el LLM responde con ese texto   (hoy: con chat())
# ```

# %%
import sys

from comun.config import DIR_DOCUMENTOS, MODELO_LLM, OLLAMA_URL
from comun.llm import chat, cliente_ollama, modelos_instalados

try:
    instalados = modelos_instalados()
except Exception as error:
    print(f"❌ No pude conectar con Ollama en {OLLAMA_URL} ({error}). Abre la app de Ollama y reintenta.")
    sys.exit(1)
if MODELO_LLM not in set(instalados) | {m.removesuffix(":latest") for m in instalados}:
    print(f"❌ Falta el modelo '{MODELO_LLM}'. Descárgalo con:  ollama pull {MODELO_LLM}")
    sys.exit(1)
print(f"✅ Ollama listo con '{MODELO_LLM}'.")

# %% [markdown]
# ## 1. Sin documento: el modelo inventa
#
# Repetimos el experimento de la lección 1 con el código de error E-47 de la máquina espresso.

# %%
SISTEMA = (
    "Eres el asistente interno de Nébula Café. Responde SOLO con la información del CONTEXTO. "
    "Si la respuesta no está en el contexto, responde exactamente: 'No lo encuentro en el documento.' "
    "Responde en español, en una o dos frases."
)
pregunta = "La máquina muestra el código E-47, ¿qué significa?"

sin_contexto = chat([{"role": "user", "content": pregunta}], temperatura=0)
print("Pregunta:", pregunta)
print("\n❌ SIN documento:\n", sin_contexto.strip()[:400])

# %% [markdown]
# ## 2. Con el documento correcto: ¡responde bien!
#
# Ahora hacemos los pasos de RAG a mano:
#
# - **Recuperar**: sabemos que los códigos de error están en `maquina_vesta_3000.md`, así que lo leemos.
# - **Aumentar**: lo pegamos en el mensaje del usuario, con la etiqueta `CONTEXTO:` antes de la pregunta.
# - **Generar**: se lo enviamos al modelo junto con un mensaje de sistema que le pide usar solo ese contexto.

# %%
def leer(nombre: str) -> str:
    return (DIR_DOCUMENTOS / nombre).read_text(encoding="utf-8")


def preguntar_con_contexto(pregunta: str, contexto: str) -> str:
    mensajes = [
        {"role": "system", "content": SISTEMA},                                   # las reglas
        {"role": "user", "content": f"CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}"},  # aumentar
    ]
    return chat(mensajes, temperatura=0)                                          # generar


manual = leer("maquina_vesta_3000.md")  # recuperar (a mano)
con_contexto = preguntar_con_contexto(pregunta, manual)
print("✅ CON el documento correcto:\n", con_contexto.strip())
print("\n¿Menciona el caudalímetro (la respuesta real)?", "sí ✅" if "caudal" in con_contexto.lower() else "no")

# %% [markdown]
# Mismo modelo, misma pregunta, misma temperatura. Lo único que cambió es **lo que el modelo tenía delante**.
# El modelo no "aprendió" nada nuevo: solo leyó el contexto y lo usó para responder, como tú en un examen a
# libro abierto.
#
# Probemos otro caso: el precio del Café Aurora, que en la lección 1 el modelo se inventó.

# %%
menu = leer("menu.md")
respuesta = preguntar_con_contexto("¿Cuánto cuesta el Café Aurora?", menu)
print("Respuesta con menu.md:", respuesta.strip())
print("¿Dice $3.900?", "sí ✅" if ("3.900" in respuesta or "3900" in respuesta) else "no")

# %% [markdown]
# ## 3. ¿Y si elijo el documento equivocado?
#
# El paso de **Recuperar** es crucial. Si le damos un documento que no tiene la respuesta, el mejor caso es
# que el modelo lo admita (gracias al mensaje de sistema). Pero nunca podrá responder bien.

# %%
equivocado = preguntar_con_contexto(pregunta, menu)  # pregunta del E-47, pero con el menú
print("Pregunta sobre E-47 con menu.md como contexto:\n", equivocado.strip())
print("\nLección: si la R (recuperar) falla, la G (generar) no puede salvarte.")

# %% [markdown]
# ## 3b. Cinco preguntas: sin RAG vs. con RAG
#
# Dos casos pueden ser suerte. Probemos con **5 preguntas** del set de evaluación de Nébula Café
# (`datos/evaluacion.json`). Para cada una: respuesta **sin** documento y **con** el documento correcto,
# si es correcta (comprobamos automáticamente si contiene el dato clave, por ejemplo "48 horas de
# anticipación") y cuántos tokens leyó el modelo (`prompt_eval_count`).

# %%
import json

from comun.config import ARCHIVO_EVALUACION

evaluacion_por_id = {q["id"]: q for q in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]}
cinco = [evaluacion_por_id[i] for i in ["e02", "e05", "e09", "e13", "e17"]]
opciones_tabla = {"temperature": 0, "num_predict": 80}

filas_rag = []
for q in cinco:
    sin = cliente_ollama.chat(model=MODELO_LLM, messages=[{"role": "user", "content": q["pregunta"]}],
                              options=opciones_tabla)
    con = cliente_ollama.chat(model=MODELO_LLM, messages=[
        {"role": "system", "content": SISTEMA},
        {"role": "user", "content": f"CONTEXTO:\n{leer(q['fuente'])}\n\nPREGUNTA: {q['pregunta']}"},
    ], options=opciones_tabla)
    clave = q["debe_contener"].lower()
    filas_rag.append((q, sin, clave in sin.message.content.lower(), con, clave in con.message.content.lower()))

print(f"{'pregunta':<62} {'SIN RAG':>14} {'CON RAG':>14}")
print(f"{'':<62} {'¿ok? tokens':>14} {'¿ok? tokens':>14}")
for q, sin, ok_sin, con, ok_con in filas_rag:
    print(f"{q['pregunta'][:61]:<62} {'✅' if ok_sin else '❌':>5} {sin.prompt_eval_count:>7} "
          f"{'✅' if ok_con else '❌':>6} {con.prompt_eval_count:>7}")
aciertos_sin = sum(f[2] for f in filas_rag)
aciertos_con = sum(f[4] for f in filas_rag)
print(f"\nSin RAG: {aciertos_sin}/5 correctas · Con RAG: {aciertos_con}/5 correctas")

print("\nLas respuestas, lado a lado (recortadas):")
for q, sin, _, con, _ in filas_rag:
    print(f"• {q['pregunta']}   (dato clave: «{q['debe_contener']}»)")
    print(f"    sin: {' '.join(sin.message.content.split())[:110]}")
    print(f"    con: {' '.join(con.message.content.split())[:110]}")

# %% [markdown]
# **Qué observar:**
#
# - Sin documento el modelo lee ~20 tokens (solo la pregunta) y casi siempre inventa o da una respuesta
#   genérica ("depende de la empresa..."). Si acierta alguna (por ejemplo, 15 días hábiles de vacaciones,
#   que coincide con la ley chilena), es **conocimiento general o suerte**, no porque conozca Nébula Café.
# - Con documento lee cientos de tokens (el documento entero) y acierta. Ese es el trato de RAG:
#   **pagar más tokens de entrada a cambio de respuestas correctas y verificables**. Por eso, en los niveles
#   siguientes, pegaremos solo los **trozos** útiles y no documentos enteros.

# %% [markdown]
# ## 4. ¿Y si meto TODOS los documentos? (la solución "prompt largo")
#
# En la lección 2 vimos que los 6 documentos de Nébula Café caben en la ventana. Entonces, ¿por qué no
# pegarlos todos siempre y olvidarnos de elegir? Midamos el costo: tokens leídos y tiempo de lectura.
#
# Usamos `cliente_ollama.chat` directamente (en vez de `chat` de `comun`) porque necesitamos dos cosas
# que `chat` no expone: leer `prompt_eval_count` y `prompt_eval_duration` de la respuesta, y pedir una
# ventana de 8.192 tokens (`num_ctx`), para asegurarnos de que todo quepa con espacio para la respuesta.

# %%
from comun import cargar_documentos


def medir(contexto: str, pregunta: str) -> tuple[str, int, float]:
    """Devuelve (respuesta, tokens de entrada, segundos que tardó el modelo en LEER esa entrada)."""
    mensajes = [
        {"role": "system", "content": SISTEMA},
        {"role": "user", "content": f"CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}"},
    ]
    r = cliente_ollama.chat(
        model=MODELO_LLM, messages=mensajes, options={"temperature": 0, "num_ctx": 8192}
    )
    # prompt_eval_duration lo mide el propio Ollama (en nanosegundos): es solo el tiempo de leer la
    # entrada, sin contar lo que tarda en cargar el modelo en memoria ni en escribir la respuesta.
    return r.message.content.strip(), r.prompt_eval_count, r.prompt_eval_duration / 1e9


todo = "\n\n".join(f"### Documento: {d['fuente']}\n{d['texto']}" for d in cargar_documentos())

resp_uno, tokens_uno, seg_uno = medir(manual, pregunta)
resp_todo, tokens_todo, seg_todo = medir(todo, pregunta)

print(f"Con 1 documento : {tokens_uno:>5} tokens de entrada · {seg_uno:5.2f} s leyendo → {resp_uno[:120]}")
print(f"Con 6 documentos: {tokens_todo:>5} tokens de entrada · {seg_todo:5.2f} s leyendo → {resp_todo[:120]}")
print(f"\nMeter todo leyó {tokens_todo / tokens_uno:.1f} veces más tokens para responder lo mismo,")
print(f"y tardó {seg_todo / seg_uno:.1f} veces más solo en leerlos.")
print("(Los segundos dependen de tu tarjeta de video y de si el PC está ocupado; los tokens son la medida fiable.)")
print("Con 6 documentos aún funciona. Con 1.000 documentos no cabría ni en la ventana máxima del modelo.")

# %% [markdown]
# ## 4b. 🔎 Profundizar: leer y escribir (prefill vs. decode)
#
# *Bloque opcional: el camino principal sigue en la sección 5.*
#
# Un LLM trabaja en dos fases, y Ollama mide cada una por separado:
#
# ```
#   LEER (prefill)   todo el prompt de una vez, en paralelo  → prompt_eval_count / prompt_eval_duration
#   ESCRIBIR (decode) un token por vez                        → eval_count / eval_duration
#   tiempo hasta el primer token (TTFT) ≈ carga del modelo + prefill
# ```
#
# Con `stream=True` recibimos la respuesta a pedacitos, así que podemos cronometrar cuándo llega el
# **primer** token. Probamos prompts de ~200, 1.000, 3.000 y 6.000 tokens y graficamos tres cosas:
# el tiempo de lectura (`prompt_eval_duration`), el tiempo hasta el primer token y la velocidad de
# escritura (tokens/s). Usamos la misma ventana de 8.192 de la sección 4, así Ollama no recarga el modelo.

# %%
import time

import matplotlib.pyplot as plt

from comun.config import DIR_SALIDAS

texto_largo = (todo + "\n\n") * 3          # ~8.700 tokens de material para recortar
filas_fases = []
for objetivo in [200, 1000, 3000, 6000]:
    trozo = texto_largo[: int(objetivo * 3.4)]   # ~3,4 caracteres por token en estos documentos
    # "Experimento N" al principio hace que cada prompt empiece distinto: así Ollama no reaprovecha
    # lo que leyó en la vuelta anterior (guarda en caché el comienzo repetido de los prompts).
    mensajes = [{"role": "user", "content": f"Experimento {objetivo}.\n{trozo}\n\nResume en dos frases de qué trata el texto."}]
    inicio = time.perf_counter()
    primer_token, final = None, None
    for parte in cliente_ollama.chat(model=MODELO_LLM, messages=mensajes, stream=True,
                                     options={"temperature": 0, "num_ctx": 8192, "num_predict": 60}):
        if primer_token is None and parte.message.content:
            primer_token = time.perf_counter() - inicio
        if parte.done:
            final = parte                        # el último pedazo trae las métricas de Ollama
    filas_fases.append((
        final.prompt_eval_count,
        final.prompt_eval_duration / 1e9,                     # nanosegundos → segundos
        primer_token,
        final.eval_count / (final.eval_duration / 1e9),       # tokens escritos por segundo
    ))

print(f"{'tokens leídos':>13} {'leer (s)':>9} {'1er token (s)':>14} {'escribe (tok/s)':>16} {'lee (tok/s)':>12}")
for leidos, seg_leer, ttft, tok_s in filas_fases:
    print(f"{leidos:>13} {seg_leer:>9.2f} {ttft:>14.2f} {tok_s:>16.0f} {leidos / seg_leer:>12.0f}")

x_tokens = [f[0] for f in filas_fases]
fig, ejes = plt.subplots(1, 3, figsize=(13, 3.6))
ejes[0].plot(x_tokens, [f[1] for f in filas_fases], marker="o", color="#2b4c7e")
ejes[0].set_title("Leer (prefill): crece con el prompt")
ejes[0].set_ylabel("prompt_eval_duration (s)")
ejes[1].plot(x_tokens, [f[2] for f in filas_fases], marker="o", color="#b03a2e")
ejes[1].set_title("Tiempo hasta el primer token")
ejes[1].set_ylabel("segundos")
ejes[2].plot(x_tokens, [f[3] for f in filas_fases], marker="o", color="#c9a227")
ejes[2].set_ylim(0, max(f[3] for f in filas_fases) * 1.3)
ejes[2].set_title("Escribir (decode): casi constante")
ejes[2].set_ylabel("tokens por segundo")
for eje in ejes:
    eje.set_xlabel("tokens del prompt")
fig.tight_layout()
DIR_SALIDAS.mkdir(exist_ok=True)
ruta = DIR_SALIDAS / "n1_prefill_decode.png"
fig.savefig(ruta, dpi=120)
print(f"\nGráfico guardado en {ruta}")
plt.show()

# %% [markdown]
# **Qué observar:**
#
# - El tiempo de **leer** y el **tiempo hasta el primer token** crecen casi en línea recta con el tamaño
#   del prompt: más contexto pegado = más espera antes de ver la primera palabra.
# - La velocidad de **escribir** cambia mucho menos (en esta máquina, entre ~60 y ~85 tokens/s: baja un
#   poco con prompts muy largos, porque cada token nuevo consulta una caché KV más grande).
# - Leer va a miles de tokens por segundo; escribir, a decenas: la GPU lee el prompt en un solo lote, pero
#   para escribir cada token tiene que recorrer todos los pesos del modelo otra vez.
# - Para RAG: cada trozo que pegas de más lo pagas en **espera inicial**. Pega solo lo útil.

# %% [markdown]
# ## 5. El verdadero problema: ¿quién elige el documento?
#
# Hasta ahora **tú** sabías dónde estaba cada respuesta. Un asistente real recibe cualquier pregunta y debe
# encontrar solo el texto útil. Intentemos automatizarlo de la forma más ingenua: **elegir el documento que
# comparte más palabras con la pregunta**.

# %%
import json
import re
import unicodedata

from comun.config import ARCHIVO_EVALUACION


def palabras_clave(texto: str) -> set[str]:
    """Minúsculas, sin tildes, solo palabras de más de 3 letras (quita 'el', 'de', 'que'...)."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return {p for p in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", texto) if len(p) > 3}


documentos = {d["fuente"]: palabras_clave(d["texto"]) for d in cargar_documentos()}


def elegir_documento(pregunta: str) -> str:
    """Devuelve el documento con más palabras en común con la pregunta."""
    p = palabras_clave(pregunta)
    return max(documentos, key=lambda fuente: len(p & documentos[fuente]))


evaluacion = json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
aciertos, fallos = 0, []
for q in evaluacion:
    if not q.get("fuente"):  # saltamos la pregunta "fuera de dominio" (capital de Francia)
        continue
    elegido = elegir_documento(q["pregunta"])
    if elegido == q["fuente"]:
        aciertos += 1
    else:
        fallos.append((q["pregunta"], elegido, q["fuente"]))

total = aciertos + len(fallos)
print(f"El buscador de palabras acertó el documento en {aciertos} de {total} preguntas ({aciertos / total:.0%}).\n")
print("Algunas en que falló:")
for texto, elegido, correcto in fallos:
    print(f"  · {texto}\n      eligió {elegido}  (la respuesta está en {correcto})")

# %% [markdown]
# Mira los fallos. Por ejemplo, *"¿Dónde encuentro la contraseña de internet?"*: la respuesta está en
# `preguntas_frecuentes.md`, en la sección **"¿Hay wifi?"**: *"la clave viene impresa en el ticket de compra"*.
# Para una persona es obvio que *contraseña* ≈ *clave* e *internet* ≈ *wifi*, pero el buscador solo compara
# palabras exactas. La única palabra en común es "donde", que también aparece en `historia.md`; hay empate
# y gana el primero de la lista: el documento equivocado. Buscar por palabras exactas no entiende el
# **significado**.
#
# Otro fallo típico: *"¿Cuántos **puntos** necesito juntar...?"* cuando el documento habla de **órbitas**.
#
# Y piensa en la escala: con 6 documentos tú puedes elegir a mano; con 6.000 documentos (o con miles de
# trozos de documentos), imposible.
#
# **La R de RAG es lo que automatizaremos.** Para buscar por significado necesitamos:
#
# - **Nivel 2 · Embeddings:** convertir el significado de un texto en números, para que "contraseña de
#   internet" y "clave del wifi" queden "cerca".
# - **Nivel 3 · Bases de datos vectoriales:** guardar miles de esos números y encontrar los más cercanos en
#   milisegundos.
#
# ```
#   HOY (a mano)                              PRÓXIMOS NIVELES (automático)
#   tú eliges el documento  ──►  RECUPERAR  ◄──  búsqueda por significado (niveles 2 y 3)
#   f"CONTEXTO: ..."        ──►  AUMENTAR
#   chat(mensajes)          ──►  GENERAR
# ```

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Pregunta con `preguntar_con_contexto` "¿Cuántas órbitas necesito para una bebida gratis?" usando
#    `preguntas_frecuentes.md` (la respuesta es **50 órbitas**) y luego usando `historia.md`. Compara.
# 2. Quita del `SISTEMA` la frase "Si la respuesta no está en el contexto..." y repite la celda del documento
#    equivocado. ¿Empieza a inventar?
# 3. Escribe una pregunta que el buscador de palabras resuelva mal (usa sinónimos: "mascota" → "perrito",
#    "precio" → "valor"...) y comprueba con `elegir_documento`.
# 4. En la celda de "meter todo", cambia `num_ctx` a `1024`. Los documentos ya no caben: ¿qué responde ahora
#    el modelo? (Ollama recorta lo que no cabe y el modelo pierde parte del contexto.)
# 5. En la tabla de 5 preguntas, cambia los ids por `"e07"` y `"e08"` (órbitas y wifi). ¿Acierta con RAG?
# 6. En el bloque 🔎 de prefill/decode, cambia `num_predict` de 60 a 200. ¿Cambia el tiempo hasta el primer
#    token? ¿Y el tiempo total?

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué cambió entre la respuesta "sin documento" y la respuesta "con documento"? ¿Cambió el modelo?
# 2. ¿Por qué no basta con pegar siempre todos los documentos en el prompt?
# 3. ¿Por qué falló el buscador de palabras con "contraseña de internet"?
# 4. En la tabla de 5 preguntas, ¿por qué `prompt_eval_count` pasa de ~20 a varios cientos con RAG?
#
# <details><summary>Respuestas (ábrelas después de pensar)</summary>
#
# 1. Solo cambió el contexto que le dimos (el paso Aumentar). El modelo es el mismo; simplemente tenía la
#    información delante, como en un examen a libro abierto.
# 2. Porque no escala: la ventana de contexto se llena, cada pregunta procesa muchos más tokens (más lento y
#    más caro) y el texto irrelevante puede distraer al modelo. Con miles de documentos ni siquiera caben.
# 3. Porque busca palabras exactas y el documento usa otras ("clave del wifi"). Hace falta buscar por
#    significado: eso son los embeddings (nivel 2) y las bases vectoriales (nivel 3).
# 4. Porque con RAG el modelo lee también el documento pegado (cientos de tokens), no solo la pregunta.
#    Ese es el costo de RAG: más tokens de entrada (y más espera antes del primer token).
# </details>
