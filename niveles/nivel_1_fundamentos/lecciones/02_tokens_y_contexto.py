# %% [markdown]
# # Lección 2 · Tokens y ventana de contexto
#
# **Objetivo:** medir de verdad cuántos tokens ocupa un texto, comparar palabras con tokens en español
# y calcular si TODOS los documentos de Nébula Café caben en la "mesa de trabajo" del modelo.
#
# **Tiempo estimado:** 45 minutos (más los bloques opcionales 🔎).
#
# **Qué necesitas encendido:** Ollama con el modelo de lenguaje del curso (`MODELO_LLM`, por defecto `gemma3:4b`).
# Opcional: `llama3.1:8b` para comparar tokenizadores y tamaños (si no lo tienes, esa parte se salta sola).
#
# Recuerda la idea de la teoría: el modelo no lee letras ni palabras, lee **tokens** (pedazos de texto).
# Y solo puede ver una cantidad limitada a la vez: la **ventana de contexto**.

# %%
import sys

from comun.config import DIR_SALIDAS, MODELO_LLM, OLLAMA_URL
from comun.llm import cliente_ollama, modelos_instalados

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
# ## 1. ¿Cómo contamos tokens? Preguntándole a Ollama
#
# Cada vez que Ollama responde, nos dice dos números:
#
# - `prompt_eval_count`: cuántos tokens **leyó** (la entrada, el prompt).
# - `eval_count`: cuántos tokens **escribió** (la salida, la respuesta).
#
# Truco: si le pedimos que genere solo 1 token en modo `raw` (sin plantilla de chat), `prompt_eval_count`
# nos dice cuántos tokens tiene exactamente nuestro texto (más 1 token especial de "inicio de texto"
# que agrega el modelo; lo restamos).

# %%
def contar_tokens(texto: str) -> int:
    """Cuántos tokens ocupa `texto` según el tokenizador del modelo de lenguaje."""
    r = cliente_ollama.generate(
        model=MODELO_LLM, prompt=texto, raw=True, options={"num_predict": 1, "temperature": 0}
    )
    return r.prompt_eval_count - TOKENS_ESPECIALES


# Calibración: medimos cuántos tokens especiales agrega el modelo por su cuenta.
TOKENS_ESPECIALES = 0
# La letra "a" sola es exactamente 1 token, así que todo lo que sobre son tokens especiales.
TOKENS_ESPECIALES = contar_tokens("a") - 1
print(f"El modelo agrega {TOKENS_ESPECIALES} token(s) especial(es) al inicio; ya lo descontamos.")
print("Tokens de 'café':", contar_tokens("café"))
print("Tokens de 'Nébula':", contar_tokens("Nébula"))

# %% [markdown]
# ## 2. Palabras vs. tokens
#
# Veamos varias frases del mundo Nébula Café. Compara la cantidad de **palabras**, **caracteres** y **tokens**.

# %%
frases = [
    "El Café Aurora cuesta $3.900.",
    "Al llamar al servicio técnico indica el código de cliente NB-2207.",
    "Una vez al mes se descalcifica la caldera.",
    "Cada persona tiene 15 días hábiles de vacaciones al año.",
    "Each person has 15 working days of vacation per year.",  # la misma idea, en inglés
    "café café café café café",
]

print(f"{'palabras':>8} {'caracteres':>10} {'tokens':>6}  {'car/token':>9}  frase")
mediciones = []
for frase in frases:
    n_palabras, n_caracteres, n_tokens = len(frase.split()), len(frase), contar_tokens(frase)
    mediciones.append((n_palabras, n_caracteres, n_tokens))
    print(f"{n_palabras:>8} {n_caracteres:>10} {n_tokens:>6}  {n_caracteres / n_tokens:>9.1f}  {frase}")

# %% [markdown]
# **Qué observar:**
#
# - Casi siempre hay **más tokens que palabras**: los números, los signos (`$`, `.`, `-`) y las palabras
#   raras ("descalcifica", "NB-2207") se parten en varios pedazos.
# - La misma idea en inglés suele usar **algo menos de tokens** que en español: los tokenizadores se
#   entrenaron con más texto en inglés. Con `gemma3:4b` la diferencia es pequeña (su tokenizador tiene un
#   vocabulario enorme y muy multilingüe); en otros modelos puede ser bastante mayor.
# - Mira la columna `car/token`: el precio `$3.900` baja mucho el promedio (cada signo y grupo de cifras
#   puede ser un token aparte), mientras que palabras comunes repetidas ("café café...") son 1 token cada una.
# - Una regla práctica útil: **1 token ≈ 4 caracteres**. No es exacta, pero sirve para estimar rápido
#   sin llamar al modelo (la implementarás en el ejercicio 1.2).

# %% [markdown]
# ## 2b. Dos modelos: dos tokenizadores y dos tamaños
#
# Cada modelo trae su propio tokenizador (su propia "tijera"). Medimos **las mismas frases** con
# `gemma3:4b` y con `llama3.1:8b` y comparamos los caracteres por token (`car/token`: más alto = más
# barato). De paso medimos cuánta memoria de video (VRAM) ocupa cada uno y a qué velocidad escribe.
#
# ⏳ La primera vez, cargar `llama3.1:8b` puede tardar 30-60 s (son ~5 GB que pasan del disco a la tarjeta).
#
# **🔎 Profundizar (de dónde salen los tokens):** el tokenizador aprende su vocabulario fusionando los pares
# de piezas más frecuentes (BPE, Gage 1994 → Sennrich 2016) o con SentencePiece (Google, 2018). Más en el
# README §2 y en `uv run curso glosario tokenizador`.

# %%
OTRO_MODELO = "llama3.1:8b"
frases_comparar = [
    "Cada persona tiene 15 días hábiles de vacaciones al año.",
    "Each person has 15 working days of vacation per year.",
    "murciélago",
    "Indica el código de cliente NB-2207.",
    "Café para llevar ☕🚀",
]


def contar_tokens_con(modelo: str, texto: str, especiales: int) -> int:
    """Como contar_tokens, pero con el modelo que elijas."""
    r = cliente_ollama.generate(model=modelo, prompt=texto, raw=True, options={"num_predict": 1, "temperature": 0})
    return r.prompt_eval_count - especiales


def vram_de(modelo: str) -> int:
    """Bytes de VRAM que ocupa `modelo` según `ollama ps` (0 si no está cargado)."""
    return next((m.size_vram for m in cliente_ollama.ps().models if m.model.startswith(modelo)), 0)


def medir_modelo(modelo: str) -> dict:
    """Tokens de cada frase, VRAM ocupada y velocidad de escritura de un modelo."""
    especiales = contar_tokens_con(modelo, "a", 0) - 1        # calibración, como antes
    vram = vram_de(modelo)                                     # medimos varias veces y nos quedamos con
    tokens = [contar_tokens_con(modelo, f, especiales) for f in frases_comparar]  # el máximo (si otro
    vram = max(vram, vram_de(modelo))                          # programa usa Ollama, puede descargarlo)
    r = cliente_ollama.generate(
        model=modelo, prompt="Escribe tres frases sobre el café.", options={"temperature": 0, "num_predict": 40}
    )
    vram = max(vram, vram_de(modelo))
    return {"tokens": tokens, "vram": vram or None, "tok_s": r.eval_count / (r.eval_duration / 1e9)}


resultados_modelos = {MODELO_LLM: medir_modelo(MODELO_LLM)}
if OTRO_MODELO in set(instalados) | {m.removesuffix(":latest") for m in instalados}:
    resultados_modelos[OTRO_MODELO] = medir_modelo(OTRO_MODELO)
else:
    print(f"(No tienes {OTRO_MODELO}: comparamos solo {MODELO_LLM}. Para verlo: ollama pull {OTRO_MODELO})\n")

cabecera = "".join(f"{m:>22}" for m in resultados_modelos)
print(f"{'frase':<58}{cabecera}")
print(f"{'':<58}" + "".join(f"{'tokens  car/token':>22}" for _ in resultados_modelos))
for i, frase in enumerate(frases_comparar):
    celdas = "".join(
        f"{res['tokens'][i]:>14} {len(frase) / res['tokens'][i]:>7.1f}" for res in resultados_modelos.values()
    )
    print(f"{frase:<58}{celdas}")

# %% [markdown]
# **Qué observar:** el español y el emoji suelen salir más baratos en `gemma3` (vocabulario de ~262.000
# piezas, muy multilingüe) y el inglés en `llama3.1` (~128.000 piezas, más centrado en inglés).
# "murciélago" se parte en varios pedazos en los dos. Moraleja: **la regla de 4 caracteres por token es una
# estimación**; la cuenta real depende del modelo.
#
# ### ¿Qué significan 4B y 8B?
#
# La **B** es de *billion*: **mil millones** de parámetros. La memoria mínima sale de una cuenta simple:
#
# ```
#   GB ≈ parámetros × bits por parámetro / 8
# ```
#
# Comparamos esa fórmula con lo que dice Ollama: `ollama show` (tamaño y cuantización) y `ollama ps` (VRAM
# que ocupa el modelo cargado, con su caché KV).

# %%
print(f"{'modelo':<14} {'parámetros':>10} {'cuantización':>13} {'fórmula 4 bits':>15} {'VRAM real':>10} {'escribe':>12}")
for modelo, res in resultados_modelos.items():
    det = cliente_ollama.show(modelo).details
    texto_parametros = det.parameter_size                      # p. ej. "3.9B"
    miles_de_millones = float(texto_parametros.rstrip("BM")) / (1000 if texto_parametros.endswith("M") else 1)
    gb_formula = miles_de_millones * 1e9 * 4 / 8 / 1e9         # parámetros × 4 bits / 8 = bytes → GB
    vram = f"{res['vram'] / 1e9:.2f} GB" if res["vram"] else "—"
    print(f"{modelo:<14} {texto_parametros:>10} {det.quantization_level:>13} {gb_formula:>12.1f} GB "
          f"{vram:>10} {res['tok_s']:>7.0f} tok/s")

print("\nLa VRAM real supera la fórmula: Q4_K_M guarda algunas partes con 6 bits, gemma3 trae además una")
print("parte para ver imágenes, y se suma la caché KV de la ventana. La fórmula es el PISO, no el total.")
print("Y el modelo más grande escribe más lento: cada token tiene que pasar por el doble de parámetros.")

if OTRO_MODELO in resultados_modelos:
    # Descargamos llama3.1:8b de la tarjeta (keep_alive=0) para dejar la VRAM libre al resto del curso.
    cliente_ollama.generate(model=OTRO_MODELO, prompt="", keep_alive=0)
    print(f"\n(Liberamos la VRAM de {OTRO_MODELO}.)")

# %% [markdown]
# ## 3. Una conversación de chat también "gasta" tokens extra
#
# En modo chat, Ollama envuelve tus mensajes en una plantilla con marcas especiales (quién habla, dónde
# empieza y termina cada turno). Esos tokens también cuentan.

# %%
mensajes = [
    {"role": "system", "content": "Responde en una sola frase."},
    {"role": "user", "content": "¿Qué es un espresso?"},
]
r = cliente_ollama.chat(model=MODELO_LLM, messages=mensajes, options={"temperature": 0, "num_predict": 60})
tokens_texto = sum(contar_tokens(m["content"]) for m in mensajes)
print("Respuesta:", r.message.content.strip())
print(f"\nTokens del texto que escribimos      : {tokens_texto}")
print(f"Tokens que leyó el modelo (entrada)  : {r.prompt_eval_count}  ← incluye la plantilla del chat")
print(f"Tokens que escribió el modelo (salida): {r.eval_count}")

# %% [markdown]
# ## 4. ¿Cuánto ocupan TODOS los documentos de Nébula Café?
#
# Ahora la pregunta importante para RAG: si quisiéramos "meter todo en el prompt", ¿cuántos tokens serían?
# Medimos cada documento de `datos/documentos/` con el tokenizador real y con la regla de 4 caracteres.

# %%
import math

from comun import cargar_documentos

documentos = cargar_documentos()
tabla = []
for doc in documentos:
    reales = contar_tokens(doc["texto"])
    estimados = math.ceil(len(doc["texto"]) / 4)
    tabla.append((doc["fuente"], len(doc["texto"].split()), reales, estimados))

print(f"{'documento':<26} {'palabras':>8} {'tokens reales':>13} {'estimados (car/4)':>18}")
for fuente, n_palabras, reales, estimados in tabla:
    print(f"{fuente:<26} {n_palabras:>8} {reales:>13} {estimados:>18}")
total_reales = sum(fila[2] for fila in tabla)
total_estimados = sum(fila[3] for fila in tabla)
total_palabras = sum(fila[1] for fila in tabla)
print(f"{'TOTAL':<26} {total_palabras:>8} {total_reales:>13} {total_estimados:>18}")
print(f"\nEn estos documentos hay {total_reales / total_palabras:.2f} tokens por palabra.")

# %% [markdown]
# ## 5. La ventana de contexto: ¿cuánto cabe en la mesa?
#
# Hay dos números distintos que conviene no confundir:
#
# - El **máximo que el modelo soporta** (lo decidió quien lo entrenó).
# - La **ventana que Ollama usa de verdad** al cargarlo (`num_ctx`). Por defecto suele ser bastante más
#   pequeña, para ahorrar memoria de la tarjeta de video. Se puede subir con `options={"num_ctx": 8192}`.

# %%
info = cliente_ollama.show(MODELO_LLM)
maximo_modelo = next(
    (v for k, v in (info.modelinfo or {}).items() if k.endswith(".context_length")), None
)
en_uso = next((m.context_length for m in cliente_ollama.ps().models if m.model.startswith(MODELO_LLM)), None)

print(f"Máximo que soporta {MODELO_LLM}: {maximo_modelo} tokens")
print(f"Ventana que Ollama está usando ahora (num_ctx): {en_uso} tokens")

ventana = en_uso or 4096
print(f"\nTodos los documentos de Nébula Café ocupan {total_reales} tokens.")
print(f"Eso es el {total_reales / ventana:.0%} de una ventana de {ventana} tokens.")
if total_reales < ventana:
    print("👉 Con 6 documentos chicos SÍ caben... aunque deja poco espacio para la pregunta y la respuesta.")
else:
    print("👉 ¡Ni siquiera caben! Lo que sobre se recortaría y el modelo no lo vería.")

# %% [markdown]
# ## 5b. Experimento: ¿qué pasa si te pasas de la ventana?
#
# Ponemos en el mensaje de sistema una regla fácil de comprobar: **"Termina SIEMPRE tu respuesta con la
# palabra NEBULA"**. Luego pegamos un relleno largo (los 6 documentos dos veces, unos 5.900 tokens) y
# preguntamos el precio del Café Aurora. Lo repetimos con `num_ctx` = 2.048, 4.096 y 8.192 y medimos:
#
# - `prompt_eval_count`: cuántos tokens leyó **de verdad**;
# - si cumplió la regla (si leyó el mensaje de sistema, debería);
# - el tiempo total y la VRAM que ocupa el modelo (`ollama ps`).
#
# ⏳ Cada cambio de `num_ctx` obliga a Ollama a recargar el modelo (unos segundos cada vez).

# %%
import time

import matplotlib.pyplot as plt

sistema_nebula = "Termina SIEMPRE tu respuesta con la palabra NEBULA, en mayúsculas."
relleno = "\n\n".join(d["texto"] for d in documentos) * 2
mensajes_nebula = [
    {"role": "system", "content": sistema_nebula},
    {"role": "user", "content": relleno + "\n\nPREGUNTA: ¿Cuánto cuesta el Café Aurora? Responde en una frase."},
]
filas_ventana = []
for num_ctx in [2048, 4096, 8192]:
    inicio = time.perf_counter()
    r = cliente_ollama.chat(
        model=MODELO_LLM, messages=mensajes_nebula, options={"temperature": 0, "num_ctx": num_ctx, "num_predict": 60}
    )
    segundos = time.perf_counter() - inicio
    respuesta = r.message.content.strip()
    vram = next((m.size_vram for m in cliente_ollama.ps().models if m.model.startswith(MODELO_LLM)), 0)
    cumple = "NEBULA" in respuesta.upper()[-25:]
    filas_ventana.append((num_ctx, r.prompt_eval_count, cumple, segundos, r.load_duration / 1e9, vram, respuesta))

enviados = max(f[1] for f in filas_ventana)  # con la ventana grande lo lee todo
print(f"Tokens enviados (sistema + relleno + pregunta + plantilla): ~{enviados}\n")
print(f"{'num_ctx':>7} {'leyó':>6} {'perdió':>7} {'¿NEBULA?':>9} {'tiempo':>8} {'(carga)':>8} {'VRAM':>8}  respuesta (final)")
for num_ctx, leidos, cumple, seg, carga, vram, resp in filas_ventana:
    print(f"{num_ctx:>7} {leidos:>6} {1 - leidos / enviados:>7.0%} {'sí ✅' if cumple else 'no ❌':>9} "
          f"{seg:>7.1f}s {carga:>7.1f}s {vram / 1e9:>6.2f}GB  …{' '.join(resp.split())[-55:]}")

fig, (izq, der) = plt.subplots(1, 2, figsize=(10, 3.8))
etiquetas = [str(f[0]) for f in filas_ventana]
izq.bar(etiquetas, [f[1] for f in filas_ventana], color=["#b03a2e" if not f[2] else "#2b4c7e" for f in filas_ventana])
izq.axhline(enviados, color="#c9a227", linestyle="--", label=f"enviados (~{enviados})")
izq.set_xlabel("num_ctx")
izq.set_ylabel("tokens que leyó de verdad")
izq.set_title("Rojo = no cumplió la regla del sistema")
izq.legend()
der.bar(etiquetas, [f[5] / 1e9 for f in filas_ventana], color="#2b4c7e")
der.set_xlabel("num_ctx")
der.set_ylabel("VRAM (GB)")
der.set_title("Ventana más grande → más caché KV")
fig.tight_layout()
ruta = DIR_SALIDAS / "n1_ventana_recorte.png"
DIR_SALIDAS.mkdir(exist_ok=True)
fig.savefig(ruta, dpi=120)
print(f"\nGráfico guardado en {ruta}")
plt.show()

# %% [markdown]
# **Qué observar:**
#
# - Con ventanas chicas, Ollama **no avisa**: recorta en silencio y se queda con más o menos **la mitad** de
#   la ventana (para dejar sitio a la respuesta). Conserva el **final** (la pregunta) y tira el
#   **principio**... donde estaba el mensaje de sistema. Por eso no dice NEBULA, y con 2.048 hasta puede
#   responder otra cosa porque perdió el menú.
# - Con 8.192 cabe todo y cumple la regla.
# - La VRAM sube con `num_ctx`: Ollama reserva la **caché KV** (las notas que guarda de cada token de la
#   ventana). En `gemma3:4b` sube poco porque casi todas sus capas solo miran los últimos 1.024 tokens; en
#   modelos como `llama3.1:8b` sube bastante más (de 5,27 a 5,93 GB al pasar de 4.096 a 8.192).
# - La única pista del recorte es `prompt_eval_count` menor que lo enviado: **revísalo siempre** cuando
#   pegues documentos largos.

# %% [markdown]
# ## 6. ¿Y si Nébula Café crece?
#
# Una empresa real no tiene 6 documentos: tiene cientos o miles (manuales, contratos, correos, actas...).
# Calculemos cuántas "ventanas" llenaríamos si cada documento ocupara lo mismo que el promedio de los nuestros.

# %%
promedio = total_reales / len(documentos)
for cantidad in [6, 100, 1_000, 10_000]:
    tokens = promedio * cantidad
    print(
        f"{cantidad:>6} documentos ≈ {tokens:>12,.0f} tokens"
        f"  →  {tokens / ventana:>8.1f} ventanas de {ventana}"
        + (f"  ·  {tokens / maximo_modelo:>6.2f} veces el máximo del modelo" if maximo_modelo else "")
    )

print("\nConclusión: 'meter todo en el prompt' funciona con pocos documentos, pero no escala.")
print("Necesitamos elegir SOLO los pedazos útiles para cada pregunta. Esa es la R de RAG (Recuperar).")

# %%
# Gráfico: tokens de cada documento comparados con la ventana de contexto.
import matplotlib.pyplot as plt

DIR_SALIDAS.mkdir(exist_ok=True)
nombres = [fila[0].removesuffix(".md") for fila in tabla]
valores = [fila[2] for fila in tabla]

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(nombres, valores, color="#2b4c7e", label="tokens del documento")
ax.axhline(sum(valores), color="#c9a227", linestyle="--", label=f"todos juntos ({sum(valores)})")
ax.axhline(ventana, color="#b03a2e", linestyle=":", label=f"ventana en uso ({ventana})")
ax.set_ylabel("tokens")
ax.set_title("¿Caben los documentos de Nébula Café en la ventana de contexto?")
ax.tick_params(axis="x", rotation=25)
ax.legend()
fig.tight_layout()
ruta = DIR_SALIDAS / "n1_tokens_por_documento.png"
fig.savefig(ruta, dpi=120)
print(f"Gráfico guardado en {ruta}")
plt.show()

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Agrega a la lista `frases` una frase con emojis (☕🚀) y otra con una palabra inventada larguísima.
#    ¿Cuántos tokens ocupan comparadas con su cantidad de caracteres?
# 2. Cambia `"num_predict": 60` en la celda del chat por `5`. ¿Qué le pasa a la respuesta? (Pista: el modelo
#    se corta porque llegó al máximo de tokens de salida.)
# 3. En la celda del crecimiento, prueba con `100_000` documentos. ¿Cuántas ventanas serían?
# 4. Mide con `contar_tokens` la pregunta "¿Cuánto cuesta el Café Aurora?" y compárala con el documento
#    `menu.md` completo. ¿Cuántas veces más grande es el documento que la pregunta?
# 5. En el experimento 5b, mueve la regla "Termina SIEMPRE con NEBULA" al FINAL del mensaje de usuario
#    (después de la pregunta) y repite con `num_ctx = 2048`. ¿Ahora la cumple? ¿Por qué?
# 6. Agrega a `frases_comparar` una frase en portugués o una línea de código Python. ¿Qué tokenizador sale más barato?

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué te dice `prompt_eval_count` y qué te dice `eval_count`?
# 2. ¿Por qué un texto en español suele ocupar más tokens que el mismo texto en inglés?
# 3. Si la ventana es de 4.096 tokens y los documentos ocupan 3.500, ¿por qué sería una mala idea
#    pegarlos todos en cada pregunta aunque "quepan"?
# 4. Con `num_ctx = 2048` el modelo ignoró la regla del sistema. ¿Desobedeció o no la leyó? ¿Cómo lo sabes?
# 5. ¿Cuántos GB ocupa como mínimo un modelo de 8B parámetros guardado en 4 bits?
#
# <details><summary>Respuestas (ábrelas después de pensar)</summary>
#
# 1. `prompt_eval_count`: tokens que el modelo leyó (entrada). `eval_count`: tokens que generó (salida).
# 2. Porque el tokenizador se entrenó con más texto en inglés, así que tiene piezas enteras para más
#    palabras inglesas; las palabras en español se parten en más pedazos.
# 3. Porque la ventana incluye también la pregunta y la respuesta: quedarían menos de 600 tokens para
#    eso. Además cada pregunta procesaría miles de tokens (más lento y, en servicios pagos, más caro), y
#    con tanto texto irrelevante el modelo se distrae más fácil.
# 4. No la leyó: `prompt_eval_count` (≈ 1.000) era mucho menor que lo enviado (≈ 5.900). Ollama recortó el
#    principio, justo donde estaba el mensaje de sistema.
# 5. 8.000.000.000 × 4 / 8 = 4.000.000.000 bytes ≈ 4 GB (en la práctica algo más: ~4,9 GB de archivo).
# </details>
