# %% [markdown]
# # Lección 2 · Mi primer embedding con Ollama
#
# **Objetivo:** pedirle a Ollama que convierta textos en vectores (embeddings), mirar cuántos números
# tienen, qué valores toman y comprobar tres propiedades: siempre miden lo mismo, el mismo texto
# da el mismo vector y el largo del texto no cambia el tamaño del vector.
#
# **Tiempo estimado:** 45 minutos.
#
# **Qué necesitas encendido:** Ollama (`http://localhost:11434`) con el modelo `bge-m3`
# (compruébalo con `ollama list`; si falta: `ollama pull bge-m3`).

# %%
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import ollama

from comun.config import DIR_SALIDAS, MODELO_EMBEDDINGS, OLLAMA_URL

DIR_SALIDAS.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)

# Hablamos con Ollama DIRECTAMENTE, sin pasar por comun, para que veas qué hay debajo.
cliente = ollama.Client(host=OLLAMA_URL)

try:
    instalados = [m.model for m in cliente.list().models]
except Exception as error:
    sys.exit(
        f"No pude conectar con Ollama en {OLLAMA_URL} ({error}).\n"
        "Abre la aplicación de Ollama (o ejecuta `ollama serve`) y vuelve a correr esta lección."
    )
if not any(nombre.split(":")[0] == MODELO_EMBEDDINGS.split(":")[0] for nombre in instalados):
    sys.exit(f"Ollama funciona, pero falta el modelo '{MODELO_EMBEDDINGS}'. Ejecuta: ollama pull {MODELO_EMBEDDINGS}")
print("Ollama responde. Modelos instalados:", instalados)
print("Modelo de embeddings que usaremos:", MODELO_EMBEDDINGS)

# %% [markdown]
# ## 1. Tu primer embedding
#
# La función `cliente.embed(model=..., input=...)` recibe un texto (o una lista de textos)
# y devuelve sus vectores. **Por debajo no hay magia:** la librería `ollama` hace una petición HTTP
# `POST http://127.0.0.1:11434/api/embed` con `{"model": "bge-m3", "input": "..."}` y Ollama responde
# un JSON con la lista `embeddings`. (Ese `/api/embed` es un *endpoint*: una "ventanilla" del servidor
# de Ollama que atiende un tipo de pedido.)
#
# Vamos a convertir una frase real de las preguntas frecuentes de Nébula Café.

# %%
frase = "Se admiten perros y gatos con correa o transportín en la terraza."
respuesta = cliente.embed(model=MODELO_EMBEDDINGS, input=frase)
vector = np.array(respuesta.embeddings[0], dtype=np.float32)

print("Frase:", frase)
print("Tipo de lo que devuelve Ollama:", type(respuesta.embeddings), "con", len(respuesta.embeddings), "vector(es)")
print("Cantidad de números (dimensiones):", vector.shape[0])
print("Los primeros 10 números:", vector[:10])
print("Tokens que leyó el modelo (prompt_eval_count):", respuesta.prompt_eval_count)

# %% [markdown]
# ### ¿De dónde sale el 1024? Pregúntale al modelo
#
# La dimensión no la eliges tú: viene **dentro del archivo del modelo**. En una terminal puedes verla con
# `ollama show bge-m3` (línea `embedding length 1024`). Desde Python, lo mismo con `cliente.show(...)`:

# %%
info = cliente.show(MODELO_EMBEDDINGS).modelinfo
arquitectura = info["general.architecture"]
print("Arquitectura      :", arquitectura)
print("embedding_length  :", info[f"{arquitectura}.embedding_length"], "<- la dimensión de cada vector")
print("block_count       :", info[f"{arquitectura}.block_count"], "<- capas del transformer (README §2)")
print("parámetros        :", f"{info['general.parameter_count'] / 1e6:.0f} millones de números aprendidos")
print("¿Coincide con len(vector)?", info[f"{arquitectura}.embedding_length"] == len(vector))

# %% [markdown]
# Son **1024 números** decimales pequeños, positivos y negativos. Ninguno, por sí solo, significa
# algo que podamos nombrar: el significado está repartido entre todos, como los píxeles de una foto.
#
# ## 2. ¿Qué valores toma? ¿Cuánto mide?

# %%
print("Valor mínimo :", round(float(vector.min()), 4))
print("Valor máximo :", round(float(vector.max()), 4))
print("Promedio     :", round(float(vector.mean()), 4))
largo_vector = float(np.linalg.norm(vector))
print("Largo (norma):", round(largo_vector, 4))
print()
if abs(largo_vector - 1.0) < 1e-3:
    print("¡El largo es 1! El endpoint /api/embed de Ollama entrega los vectores ya NORMALIZADOS.")
    print("Por eso el producto punto y el coseno darán lo mismo (lo verás en la lección 3).")
else:
    print("El largo NO es 1: este servidor no normalizó el vector.")
    print("Tendrás que usar la similitud coseno completa, no solo el producto punto.")

# %% [markdown]
# ### ¿Quién normaliza: el modelo o Ollama?
#
# Es fácil creer que "bge-m3 normaliza". En realidad quien divide por el largo es **el endpoint
# `/api/embed`** de Ollama. Ollama tiene además un endpoint antiguo (*legado*), `/api/embeddings`,
# que devuelve el vector **tal como sale del modelo**, sin normalizar. Comparemos los dos con la misma frase:
#
# - **Antes** (legado `/api/embeddings`): ¿cuánto mide?
# - **Después** (`/api/embed`): ¿cuánto mide? ¿Apuntan hacia el mismo lado (coseno)?

# %%
legado = np.array(cliente.embeddings(model=MODELO_EMBEDDINGS, prompt=frase).embedding, dtype=np.float32)
coseno_endpoints = float(vector @ legado / (np.linalg.norm(vector) * np.linalg.norm(legado)))
print(f"/api/embeddings (legado): largo = {np.linalg.norm(legado):.3f}")
print(f"/api/embed      (actual): largo = {np.linalg.norm(vector):.3f}")
print(f"Coseno entre los dos    : {coseno_endpoints:.6f}  -> misma dirección, distinto largo")
print("Moraleja: si mezclas vectores de los dos endpoints y usas producto punto, los del legado")
print(f"'ganan' solo por ser unas {np.linalg.norm(legado):.0f} veces más largos. Normaliza siempre o usa coseno.")

# %%
fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(range(len(vector)), vector, width=1.0, color="tab:blue")
ax.set_title(f"Los {len(vector)} números del embedding de: «{frase[:40]}...»")
ax.set_xlabel("dimensión")
ax.set_ylabel("valor")
plt.savefig(DIR_SALIDAS / "n2_02_embedding_barras.png", dpi=110, bbox_inches="tight")
plt.show()
print("Gráfico guardado en salidas/n2_02_embedding_barras.png")

# %% [markdown]
# ## 3. Varios textos de una vez
#
# Puedes mandar una lista y Ollama devuelve un vector por texto. Es mucho más rápido que
# ir de uno en uno. Juntamos los vectores en una **matriz**: una fila por texto, una columna por dimensión.

# %%
textos = [
    "¿Puedo ir con mi mascota?",
    "Se admiten perros y gatos con correa.",
    "El wifi es gratuito y la clave viene en el ticket.",
]
inicio = time.perf_counter()
matriz = np.array(cliente.embed(model=MODELO_EMBEDDINGS, input=textos).embeddings, dtype=np.float32)
print(f"Embeddings calculados en {time.perf_counter() - inicio:.2f} s")
print("Forma de la matriz (textos, dimensiones):", matriz.shape)
print()
print("Primeras 6 dimensiones de cada texto:")
for texto, fila in zip(textos, matriz):
    print(f"  {fila[:6]}  <- {texto}")
print()
print("A simple vista no se nota quién se parece a quién: para eso necesitamos medir el ángulo (lección 3).")
print("Adelanto con el producto punto (sirve porque los vectores miden 1):")
print("  mascota vs perros:", round(float(matriz[0] @ matriz[1]), 3))
print("  mascota vs wifi  :", round(float(matriz[0] @ matriz[2]), 3))

# %% [markdown]
# ## 4. Mismo texto, mismo vector
#
# Un modelo de embeddings es **determinista**: el mismo texto con el mismo modelo
# produce siempre el mismo vector. Esto es lo que permite guardar los embeddings de los documentos
# una vez y compararlos después con las preguntas.

# %%
otra_vez = np.array(cliente.embed(model=MODELO_EMBEDDINGS, input=frase).embeddings[0], dtype=np.float32)
print("¿Mismo vector al repetir la frase?", bool(np.allclose(vector, otra_vez, atol=1e-5)))

casi_igual = "se admiten perros y gatos con correa o transportín en la terraza"  # sin mayúscula ni punto
v_casi = np.array(cliente.embed(model=MODELO_EMBEDDINGS, input=casi_igual).embeddings[0], dtype=np.float32)
print("Cambiando mayúscula y punto final, ¿idéntico?", bool(np.allclose(vector, v_casi, atol=1e-5)))
print("Pero muy parecido: producto punto =", round(float(vector @ v_casi), 4))

# %% [markdown]
# ### ¿Qué cambios mueven el vector y cuáles no? (tabla antes → después)
#
# Probemos la misma frase en varias "versiones" y midamos dos cosas contra el vector original:
# la **diferencia máxima absoluta** (el número que más cambió) y el **coseno**.
#
# - **Sola** vs **dentro de un lote de 32 textos**: ¿influye el resto del lote?
# - **Con espacio final** y **con salto de línea** en vez de un espacio.
# - **Minúsculas y sin punto** (un cambio real del texto).

# %%
relleno = [f"Frase de relleno número {k} sobre el menú de Nébula Café." for k in range(31)]
en_lote = np.array(cliente.embed(model=MODELO_EMBEDDINGS, input=relleno[:15] + [frase] + relleno[15:]).embeddings[15])
versiones = {
    "repetida sola": otra_vez,
    "dentro de un lote de 32": en_lote,
    "con espacio final": cliente.embed(model=MODELO_EMBEDDINGS, input=frase + " ").embeddings[0],
    "salto de línea en vez de espacio": cliente.embed(model=MODELO_EMBEDDINGS,
                                                      input=frase.replace(" en la terraza", "\nen la terraza")).embeddings[0],
    "minúsculas y sin punto": v_casi,
}
print(f"{'versión':34s} {'dif. máx. absoluta':>19s} {'coseno':>9s}")
for nombre_version, v_version in versiones.items():
    v_version = np.asarray(v_version, dtype=np.float32)
    dif = float(np.max(np.abs(vector - v_version)))
    cos_v = float(vector @ v_version / (np.linalg.norm(vector) * np.linalg.norm(v_version)))
    print(f"{nombre_version:34s} {dif:19.6f} {cos_v:9.4f}")
print()
print("Lo que medimos en esta máquina (Ollama 0.34, bge-m3): el lote, el espacio final y el salto de línea")
print("dan el MISMO vector (el tokenizador trata los espacios en blanco como separadores). Cambiar")
print("mayúsculas y puntuación sí lo mueve. En otras GPU o versiones pueden aparecer diferencias")
print("diminutas (del orden de 0.000001) por el orden de las sumas: compara siempre con tolerancia.")

# %% [markdown]
# ### Contraste: un LLM NO es determinista (a temperatura alta)
#
# Un modelo de embeddings hace siempre la misma cuenta. Un LLM, en cambio, **elige** cada palabra
# sorteando entre las más probables; la `temperatura` controla cuánto se arriesga. Pidámosle a
# `gemma3:4b` la misma frase 3 veces con temperatura 0,8 (si está instalado):

# %%
modelo_llm = "gemma3:4b"
if any(nombre.startswith(modelo_llm) for nombre in instalados):
    for intento in range(3):
        r = cliente.chat(model=modelo_llm, messages=[{"role": "user", "content": "Describe Nébula Café en una frase."}],
                         options={"temperature": 0.8, "num_predict": 30})
        print(f"  Respuesta {intento + 1}: {r.message.content.strip()[:120]}")
    print("Tres respuestas distintas para la misma pregunta. Por eso los VECTORES se calculan una vez y se")
    print("guardan, mientras que las respuestas del LLM se generan de nuevo cada vez.")
else:
    print(f"No tienes {modelo_llm}: me salto el contraste (es opcional).")

# %% [markdown]
# ### 🔎 Profundizar (opcional): mayúsculas, tildes y normalización Unicode
#
# - **bge-m3** conserva mayúsculas y tildes: "café", "cafe" y "CAFÉ" dan vectores parecidos pero distintos.
#   En español importa ("papá" ≠ "papa", "té" ≠ "te").
# - **nomic-embed-text** usa un tokenizador de BERT *uncased* (sin mayúsculas): pasa todo a minúsculas
#   y **quita las tildes** antes de leer. Para él, "café", "cafe" y "CAFÉ" son **exactamente** el mismo texto.
# - **Unicode**: una "é" se puede escribir como **un** carácter (forma **NFC**) o como "e" + una tilde
#   suelta (forma **NFD**). Se ven idénticas pero son textos distintos para Python (`len` 4 vs 5).
#   `unicodedata.normalize("NFC", texto)` las unifica. Los tokenizadores de ambos modelos ya lo hacen
#   por dentro, pero conviene normalizar antes de comparar textos o buscar palabras exactas (nivel 5).

# %%
import unicodedata

nfc, nfd = unicodedata.normalize("NFC", "café"), unicodedata.normalize("NFD", "café")
print(f"NFC: len={len(nfc)} | NFD: len={len(nfd)} | ¿iguales para Python? {nfc == nfd}")
variantes = ["café", "cafe", "CAFÉ", "papá", "papa", nfc, nfd]
modelos_tildes = [MODELO_EMBEDDINGS] + (["nomic-embed-text"] if any(n.startswith("nomic-embed-text") for n in instalados) else [])
for modelo_t in modelos_tildes:
    vt = np.array(cliente.embed(model=modelo_t, input=variantes).embeddings, dtype=np.float32)
    def cos_t(i, j):
        return float(vt[i] @ vt[j] / (np.linalg.norm(vt[i]) * np.linalg.norm(vt[j])))
    print(f"{modelo_t:17s} café/cafe {cos_t(0, 1):.3f} | café/CAFÉ {cos_t(0, 2):.3f} | papá/papa {cos_t(3, 4):.3f}"
          f" | NFC/NFD {cos_t(5, 6):.3f} | dif. máx. café/cafe = {np.max(np.abs(vt[0] - vt[1])):.4f}")
print("Una diferencia máxima de 0.0000 significa vector IDÉNTICO: ese modelo no ve la tilde.")

# %% [markdown]
# ## 5. El largo del texto no cambia el tamaño del vector
#
# Una palabra y un párrafo entero producen vectores del **mismo tamaño**. El embedding es un
# "resumen" de tamaño fijo del significado. (Ojo: si el texto es muy largo, el resumen se vuelve
# más difuso; por eso en el nivel 4 aprenderás a cortar los documentos en trozos).

# %%
corto = "café"
largo = (
    "Nébula Café fue fundada el 14 de marzo de 2019 en el Cerro Alegre de Valparaíso por Inés Carvajal "
    "y Tomás Riquelme, dos astrónomos aficionados que se conocieron en un taller de observación del cielo "
    "nocturno. El primer local se llamaba La Cúpula."
)
vs = np.array(cliente.embed(model=MODELO_EMBEDDINGS, input=[corto, largo]).embeddings)
print(f"'{corto}' ({len(corto)} caracteres) -> vector de {vs[0].shape[0]} números")
print(f"Párrafo de historia ({len(largo)} caracteres) -> vector de {vs[1].shape[0]} números")

# %% [markdown]
# ## 5b. Los tokens: lo primero que hace el modelo con tu texto
#
# Antes de calcular nada, el modelo corta el texto en **tokens** (trozos de palabra) con su
# **tokenizador**. Cada modelo trae el suyo:
#
# | Modelo | Tokenizador | Vocabulario | Pensado para |
# |---|---|---|---|
# | `bge-m3` | SentencePiece (de XLM-RoBERTa) | ~250.000 piezas | +100 idiomas |
# | `nomic-embed-text` | WordPiece (de BERT, sin mayúsculas) | ~30.000 piezas | inglés |
#
# Ollama nos dice cuántos tokens leyó en `prompt_eval_count` (incluye 2 tokens especiales de inicio y
# fin). Si el archivo del tokenizador de bge-m3 está en `datos/modelos/` (lo descarga el laboratorio),
# también veremos las **piezas** reales.

# %%
from comun.config import DIR_DATOS

archivo_tokenizador = DIR_DATOS / "modelos" / "tokenizer_bge_m3.json"
tokenizador = None
if archivo_tokenizador.exists():
    from tokenizers import Tokenizer

    tokenizador = Tokenizer.from_file(str(archivo_tokenizador))

frases_tokens = ["Se admiten perros y gatos con correa.", "Dogs and cats are welcome on a leash.",
                 "Constelación", "E-47", "Vesta 3000", "☕"]
hay_nomic = any(n.startswith("nomic-embed-text") for n in instalados)


def contar_tokens(modelo_c: str, texto: str) -> int:
    return cliente.embed(model=modelo_c, input=texto).prompt_eval_count


tokens_bge = {t: contar_tokens(MODELO_EMBEDDINGS, t) for t in frases_tokens}  # primero todo con un modelo
tokens_nomic = {t: contar_tokens("nomic-embed-text", t) for t in frases_tokens} if hay_nomic else {}
print(f"{'texto':40s} {'bge-m3':>7s} {'nomic':>6s}  piezas de bge-m3")
for t in frases_tokens:
    piezas = tokenizador.encode(t).tokens[1:-1] if tokenizador else "(sin archivo del tokenizador)"
    print(f"{t:40s} {tokens_bge[t]:7d} {tokens_nomic.get(t, '-'):>6}  {piezas}")
print()
print("Fíjate: 'Constelación' no es UNA pieza: se arma con trozos ('Con', 'stel', 'ación').")
print("El modelo entiende una palabra rara por sus piezas (lección 5). El emoji ☕ sí existe en el")
print("vocabulario multilingüe de bge-m3; el vocabulario inglés de nomic lo cambia por un token 'desconocido'.")
if hay_nomic:
    emojis = np.array(cliente.embed(model="nomic-embed-text", input=["☕", "🍕", "🐶"]).embeddings)
    print("Prueba: en nomic, ¿☕, 🍕 y 🐶 dan el MISMO vector?",
          bool(np.allclose(emojis[0], emojis[1]) and np.allclose(emojis[0], emojis[2])),
          "-> para él los tres son el mismo token [UNK] (desconocido).")

# %% [markdown]
# ## 5c. ¿Qué pasa DENTRO del modelo? De muchos tokens a UN vector (pooling)
#
# ```
#  "Se admiten perros"
#        │ tokenizador
#        ▼
#  [<s>] [Se] [admit] [en] [per] [ros] [</s>]      ← tokens
#        │ tabla de vectores (un vector por token)
#        ▼
#  ┌────────── 24 capas de "atención" (bge-m3) ──────────┐
#  │ cada token mira a los demás y ajusta su vector       │
#  │ ("perros" se tiñe de "admiten": contexto)            │
#  └──────────────────────────────────────────────────────┘
#        ▼
#  un vector POR TOKEN (7 vectores de 1024)
#        │ POOLING: juntar todo en uno
#        ▼
#  bge-m3: se queda con el vector del token especial inicial ([CLS] = <s>)
#  nomic : PROMEDIA los vectores de todos los tokens (mean pooling)
#        ▼
#  UN vector de 1024 (o 768) para todo el texto
# ```
#
# Ollama nos dice qué pooling usa cada modelo (`pooling_type`: 1 = promedio, 2 = CLS, 3 = último token):

# %%
nombres_pooling = {1: "promedio de los tokens (mean)", 2: "token inicial [CLS]", 3: "último token (last)"}
for modelo_p in [MODELO_EMBEDDINGS] + (["nomic-embed-text"] if hay_nomic else []):
    info_p = cliente.show(modelo_p).modelinfo
    arq = info_p["general.architecture"]
    print(f"{modelo_p:17s} pooling_type = {info_p[f'{arq}.pooling_type']} -> {nombres_pooling.get(info_p[f'{arq}.pooling_type'])}"
          f" | capas = {info_p[f'{arq}.block_count']}")

# %% [markdown]
# ### Experimento: un texto con DOS temas
#
# Si haces esto → embebes "Se admiten perros. El wifi es gratis." entero →
# pasa esto → el vector queda **a medio camino** entre los dos temas.
#
# Comparamos tres vectores contra dos preguntas:
# 1. el texto **entero** (lo que hace el pooling del modelo),
# 2. el **promedio renormalizado** de las dos frases embebidas por separado,
# 3. la frase **justa** para cada pregunta, sola.

# %%
partes = ["Se admiten perros.", "El wifi es gratis."]
entero_txt = " ".join(partes)
preguntas_pool = ["¿puedo ir con mi perro?", "¿hay wifi?"]
vp = np.array(cliente.embed(model=MODELO_EMBEDDINGS, input=[entero_txt] + partes + preguntas_pool).embeddings)
v_entero, v_perros, v_wifi, q_perro, q_wifi = vp
promedio = (v_perros + v_wifi) / 2
promedio = promedio / np.linalg.norm(promedio)  # el promedio ya no mide 1: hay que renormalizar


def cos_p(x, y):
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


print(f"{'vector':38s} {'vs ¿perro?':>11s} {'vs ¿wifi?':>10s}")
print(f"{'texto entero (pooling del modelo)':38s} {cos_p(v_entero, q_perro):11.3f} {cos_p(v_entero, q_wifi):10.3f}")
print(f"{'promedio renormalizado de las frases':38s} {cos_p(promedio, q_perro):11.3f} {cos_p(promedio, q_wifi):10.3f}")
print(f"{'la frase justa, sola':38s} {cos_p(v_perros, q_perro):11.3f} {cos_p(v_wifi, q_wifi):10.3f}")
print(f"\nCoseno entre 'texto entero' y 'promedio de frases': {cos_p(v_entero, promedio):.3f} (parecidos, NO iguales)")
print("Conclusión: cada frase sola responde mejor a SU pregunta que el texto mezclado. Un trozo con muchos")
print("temas termina en un vector 'tibio' que no gana en ninguna búsqueda. Por eso en el nivel 4 vas a")
print("TROCEAR los documentos en pedazos de un solo tema.")

# %% [markdown]
# ## 6. Esto ya está en `comun`
#
# Escribir `cliente.embed(...)` y convertir a numpy cada vez es repetitivo. En el proyecto ya existe
# `comun.embed(textos)`, que hace exactamente esto y **siempre** devuelve una matriz `(n_textos, dimensiones)`.
# Desde ahora lo usaremos así:

# %%
from comun import embed

m = embed(["Café Aurora", "Eclipse"])
print("comun.embed devuelve forma:", m.shape, "y tipo", m.dtype)
print("¿Coincide con lo que calculamos a mano?",
      bool(np.allclose(embed(frase)[0], vector, atol=1e-5)))

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Calcula el embedding de una sola letra (`"a"`) y de un emoji (`"☕"`). ¿Siguen siendo 1024 números? ¿Siguen midiendo 1?
# 2. Escribe la misma frase en inglés (`"Dogs and cats are welcome on the terrace."`) y compara su producto punto con `vector`.
# 3. Cambia el orden de las palabras de `frase` y compara. ¿Cuánto cambia?
# 4. Si tienes `nomic-embed-text` (`ollama list`), cambia `MODELO_EMBEDDINGS` por `"nomic-embed-text"` en la celda 1. ¿Cuántas dimensiones salen ahora? ¿Qué dice `cliente.show(...)`?
# 5. En el experimento de los dos temas, agrega una tercera frase ("El Café Aurora cuesta $3.900.") al texto entero. ¿Baja más el coseno con "¿hay wifi?"?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Cuántos números tiene un embedding de `bge-m3`? ¿Depende del largo del texto?
# 2. ¿Por qué es importante que el mismo texto produzca siempre el mismo vector?
# 3. ¿Qué significa que el largo (norma) del vector sea 1?
#
# <details><summary>Respuestas</summary>
#
# 1. 1024, sin importar si el texto es una palabra o un párrafo.
# 2. Porque guardamos los vectores de los documentos una sola vez y luego los comparamos con los de las preguntas; si cambiaran, las comparaciones no servirían.
# 3. Que el vector está normalizado: solo importa su dirección, y el producto punto con otro vector normalizado es directamente el coseno.
#
# </details>
