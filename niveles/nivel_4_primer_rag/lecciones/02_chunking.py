# %% [markdown]
# # Lección 4.2 · Trocear documentos (chunking)
#
# **Objetivo:** entender por qué se trocean los documentos antes de indexarlos y
# comparar cinco estrategias con estadísticas y ejemplos que puedas ver.
#
# **Tiempo estimado:** 70 minutos (más los bloques opcionales 🔎 Profundizar).
#
# **Qué necesitas encendido:** Ollama con `bge-m3` para las partes con embeddings
# (si no está, esas celdas se saltan con un aviso y el resto funciona igual). La
# sección 9 y el bloque opcional "🔎 Profundizar A" usan también el LLM del curso
# (`gemma3:4b`) si está instalado.
#
# Los bloques marcados **🔎 Profundizar** son opcionales: puedes saltarlos en una
# primera pasada sin perder el hilo.
#
# La idea en una imagen: no le pasas a alguien un libro entero para que te diga un
# precio; le pasas **la página justa**. Trocear es preparar esas "páginas".
#
# ```
#   documento largo                     trozos (chunks)
#   ┌──────────────────┐               ┌──────┐ ┌──────┐ ┌──────┐
#   │ # Manual Vesta   │   trocear     │ [1]  │ │ [2]  │ │ [3]  │ ...
#   │ ## Receta        │  ─────────►   │receta│ │limp. │ │error │
#   │ ## Limpieza ...  │               └──────┘ └──────┘ └──────┘
#   └──────────────────┘          cada trozo = 1 embedding = 1 punto en Qdrant
# ```

# %%
import re
import statistics
import urllib.request

import matplotlib.pyplot as plt

from comun import cargar_documentos
from comun.config import DIR_SALIDAS, MODELO_EMBEDDINGS, OLLAMA_URL

DIR_SALIDAS.mkdir(exist_ok=True)
docs = cargar_documentos()
manual = next(d for d in docs if d["fuente"] == "maquina_vesta_3000.md")


def hay_ollama_con_embeddings() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=3):
            pass
        from comun import modelos_instalados

        return any(m.split(":")[0] == MODELO_EMBEDDINGS.split(":")[0] for m in modelos_instalados())
    except Exception:
        return False


USAR_EMBEDDINGS = hay_ollama_con_embeddings()
if USAR_EMBEDDINGS:
    from comun import embed, normalizar
    print(f"Ollama y {MODELO_EMBEDDINGS} disponibles: haremos también los experimentos con embeddings.")
else:
    print(f"AVISO: no encuentro Ollama o el modelo {MODELO_EMBEDDINGS}. Me salto las celdas con embeddings.")
    print("Para activarlas: abre Ollama y ejecuta  ollama pull bge-m3")

# %% [markdown]
# ## 1. ¿Por qué trocear? Dos razones
#
# **Razón 1 · Límite de contexto.** El LLM solo puede leer una cantidad limitada de
# tokens por pregunta (su "ventana de contexto", nivel 1). Nuestro corpus cabe,
# pero una empresa real tiene miles de páginas. Además, cuanto más texto le pasas,
# más lento y caro es, y más fácil es que se "distraiga".
#
# **Razón 2 · Precisión de la búsqueda.** Un embedding resume un texto en un solo
# vector. Si el texto habla de 10 cosas, el vector es un "promedio" de las 10 y no
# se parece mucho a ninguna. Un trozo que habla de **una sola cosa** produce un
# vector nítido.
#
# ```
#   documento entero  ──►  vector "promedio" (precios + alérgenos + desayuno...)
#   sección "Bebidas de autor"  ──►  vector nítido (Café Aurora, Eclipse...)
# ```
#
# Comprobémoslo con dos preguntas. Comparamos cada una con tres textos de distinto
# tamaño: **todo el corpus junto**, **el documento** donde está la respuesta y solo
# **la sección** que la contiene.

# %%
from comun import trocear_markdown

todo_el_corpus = "\n\n".join(d["texto"] for d in docs)
por_fuente = {d["fuente"]: d for d in docs}
comparaciones = [
    ("¿Qué significa el código de error E-47?", "maquina_vesta_3000.md", "Códigos de error"),
    ("¿Cuántos días de vacaciones tengo?", "politicas_empleados.md", "Vacaciones"),
]
if USAR_EMBEDDINGS:
    for pregunta, fuente, seccion in comparaciones:
        trozo = next(t for t in trocear_markdown(por_fuente[fuente]) if t["seccion"] == seccion)
        textos = [todo_el_corpus, por_fuente[fuente]["texto"], trozo["texto"]]
        v = normalizar(embed([pregunta] + textos))
        print(f"Pregunta: {pregunta}")
        print(f"  vs TODO el corpus   ({len(textos[0]):5d} caracteres): {v[0] @ v[1]:.3f}")
        print(f"  vs el documento     ({len(textos[1]):5d} caracteres): {v[0] @ v[2]:.3f}")
        print(f"  vs un trozo de esa sección ({len(textos[2]):5d} caracteres): {v[0] @ v[3]:.3f}")
        print()
    print("Cuanto más enfocado el texto, más se parece a la pregunta: por eso troceamos.")
else:
    print("(Celda saltada: necesita embeddings)")

# %% [markdown]
# ## 2. Estrategia A · Tamaño fijo por caracteres
#
# La más simple: cortar cada `tamano` caracteres, como con una guillotina.
# Es rápida, pero **no sabe nada del texto**: corta palabras, frases y hasta
# separa un código de error de su explicación.

# %%
def trocear_caracteres(texto: str, tamano: int, solapamiento: int = 0) -> list[str]:
    """Ventanas de `tamano` caracteres; cada una empieza `tamano - solapamiento` después de la anterior."""
    paso = tamano - solapamiento
    trozos, inicio = [], 0
    while True:
        trozos.append(texto[inicio : inicio + tamano])
        if inicio + tamano >= len(texto):
            return trozos
        inicio += paso


codigos = manual["texto"][manual["texto"].index("## Códigos de error") :]
codigos = codigos[: codigos.index("## Servicio técnico")].strip()

for i, t in enumerate(trocear_caracteres(codigos, 120)[:5], start=1):
    print(f"[{i}] |{t}|")
    print()

# %% [markdown]
# Mira los bordes marcados con `|`. Verás palabras partidas por la mitad
# (`persist|e`, `lla|ve`) y, peor, explicaciones cortadas: el trozo 4 termina en
# `**E-47**: Fallo del caudalímetro del|` y lo que hay que hacer ("seguir con el
# grupo 1 y llamar al servicio técnico") quedó en el trozo 5. Lo mismo le pasa a
# `**E-58**: Bloqueo por falta|`. Si alguien pregunta qué hacer con ese código, el
# trozo que más se parece (el que contiene el código) **no tiene la respuesta completa**.
#
# ¿Cuántos trozos terminan a mitad de palabra?

# %%
def corta_palabra(texto: str, inicio: int, tamano: int) -> bool:
    fin = inicio + tamano
    return fin < len(texto) and texto[fin - 1].isalnum() and texto[fin].isalnum()


tamano = 120
trozos_a = trocear_caracteres(manual["texto"], tamano)
cortes = sum(corta_palabra(manual["texto"], i * tamano, tamano) for i in range(len(trozos_a)))
print(f"Manual Vesta en trozos de {tamano} caracteres: {len(trozos_a)} trozos, {cortes} cortan una palabra.")

# %% [markdown]
# ## 3. Estrategia B · Por párrafos
#
# En vez de contar caracteres, cortamos donde el autor ya separó las ideas: en las
# **líneas en blanco**. Así nunca partimos una frase.

# %%
def trocear_parrafos_simple(texto: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", texto) if p.strip()]


parrafos = trocear_parrafos_simple(manual["texto"])
for i, p in enumerate(parrafos[:6], start=1):
    print(f"[{i}] ({len(p)} caracteres) {p[:90]!r}")

# %% [markdown]
# Mejor: cada trozo es una idea completa. Pero mira el problema: los títulos
# (`## Limpieza semanal`) quedan como **trozos sueltos de 20 caracteres** que no
# sirven para nada, y algunos párrafos son larguísimos.
#
# La solución es **agrupar** párrafos consecutivos hasta un tamaño máximo (y cortar
# solo los que se pasan). Eso lo programarás tú en el **ejercicio 4.2**.
#
# ## 4. Estrategia C · Con solapamiento
#
# Si cortas sí o sí en algún lugar, lo que está justo en el borde queda
# "huérfano". El **solapamiento** (overlap) repite el final de un trozo al inicio
# del siguiente, como cuando lees una novela y en el capítulo nuevo te recuerdan
# lo último que pasó.
#
# ```
#   sin solapamiento:  [aaaaaaaaaa][bbbbbbbbbb][cccccccccc]
#   con solapamiento:  [aaaaaaaaaa]
#                              [aaabbbbbbb]
#                                      [bbbccccccc]
# ```

# %%
con_solape = trocear_caracteres(codigos, 120, solapamiento=40)
print("Trozo 1:", repr(con_solape[0]))
print("Trozo 2:", repr(con_solape[1]))
print("\nTexto repetido en ambos:", repr(con_solape[0][-40:]))
print(f"\nSin solapamiento: {len(trocear_caracteres(codigos, 120))} trozos. "
      f"Con 40 de solapamiento: {len(con_solape)} trozos (más trozos = más espacio y más embeddings).")

# %% [markdown]
# ## 5. Estrategia D · Respetando el Markdown (por secciones)
#
# Nuestros documentos tienen estructura: `#` título, `##` secciones. Cada sección
# trata **un tema**. ¡Es el corte natural! Usamos los encabezados para dividir y
# guardamos el nombre de la sección como metadato.

# %%
def secciones_markdown(texto: str) -> list[dict]:
    """Divide un Markdown en secciones. Devuelve [{"titulo_doc", "seccion", "cuerpo"}]."""
    titulo_doc, seccion, lineas, resultado = "", "Introducción", [], []

    def cerrar():
        cuerpo = "\n".join(lineas).strip()
        if cuerpo:
            resultado.append({"titulo_doc": titulo_doc, "seccion": seccion, "cuerpo": cuerpo})

    for linea in texto.splitlines():
        if linea.startswith("# "):
            cerrar()
            titulo_doc, seccion, lineas = linea[2:].strip(), "Introducción", []
        elif linea.startswith("## "):
            cerrar()
            seccion, lineas = linea[3:].strip(), []
        else:
            lineas.append(linea)
    cerrar()
    return resultado


for s in secciones_markdown(manual["texto"]):
    print(f"{s['seccion']:26s} {len(s['cuerpo']):4d} caracteres | {s['cuerpo'][:50]!r}")

# %% [markdown]
# ## 6. Estrategia E · Encabezado contextual
#
# Un trozo como *"Cada domingo se remojan los portafiltros..."* no dice de qué
# máquina habla ni que es la limpieza semanal. Si lo lees suelto, te falta
# contexto... y al embedding le pasa lo mismo.
#
# El truco: **escribir delante del trozo el título del documento y la sección**.
#
# ```
#   sin encabezado:   "Cada domingo se remojan los portafiltros..."
#   con encabezado:   "Manual de la máquina espresso Vesta 3000 — Limpieza semanal
#                      Cada domingo se remojan los portafiltros..."
# ```

# %%
semanal = next(s for s in secciones_markdown(manual["texto"]) if s["seccion"] == "Limpieza semanal")
sin_encabezado = semanal["cuerpo"]
con_encabezado = f"{semanal['titulo_doc']} — {semanal['seccion']}\n{semanal['cuerpo']}"
print("CON ENCABEZADO:\n" + con_encabezado + "\n")

pregunta = "¿Qué limpieza semanal necesita la máquina Vesta 3000?"
if USAR_EMBEDDINGS:
    v = normalizar(embed([pregunta, sin_encabezado, con_encabezado]))
    print(f"Pregunta: {pregunta}")
    print(f"  similitud SIN encabezado: {v[0] @ v[1]:.3f}")
    print(f"  similitud CON encabezado: {v[0] @ v[2]:.3f}")
    print("El encabezado le da al trozo el contexto que le faltaba.")
else:
    print("(Comparación saltada: necesita embeddings)")

# %% [markdown]
# ## 7. Comparemos las estrategias con estadísticas
#
# Troceamos **todo el corpus** con cada estrategia y medimos:
#
# - cuántos trozos salen y de qué largo (promedio, mínimo, máximo);
# - qué porcentaje de trozos termina "limpio" (en `.`, `:`, `?`, `!` o `|`);
# - **códigos separados**: de los 5 códigos de error del manual (`- **E-12**: ...`),
#   cuántos quedan partidos, es decir, sin ningún trozo que tenga la línea completa
#   (código + explicación);
# - **aciertos top-3**: con las 19 preguntas de `datos/evaluacion.json` que tienen
#   respuesta, en cuántas el trozo con el dato (`debe_contener`) queda entre los 3
#   más parecidos (búsqueda en memoria con `bge-m3`, sin Qdrant).
#
# La estrategia E es la de `comun.trocear_documentos`: secciones Markdown +
# agrupación por párrafos hasta 600 caracteres + solapamiento de 100 + encabezado.

# %%
import json

import numpy as np

from comun import trocear_documentos
from comun.config import ARCHIVO_EVALUACION


def termina_limpio(trozo: str) -> bool:
    return trozo.rstrip()[-1:] in {".", ":", "?", "!", "|"}


lineas_codigo = [linea[2:] for linea in manual["texto"].splitlines() if linea.startswith("- **E-")]
evaluacion = [e for e in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"] if e.get("fuente")]


def codigos_separados(trozos: list[str]) -> int:
    return sum(not any(linea in t for t in trozos) for linea in lineas_codigo)


def aciertos_top3(trozos: list[str]) -> str:
    if not USAR_EMBEDDINGS:
        return "-"
    sims = normalizar(embed([e["pregunta"] for e in evaluacion])) @ normalizar(embed(trozos)).T
    aciertos = sum(any(e["debe_contener"] in trozos[i] for i in np.argsort(-sims[j])[:3])
                   for j, e in enumerate(evaluacion))
    return f"{aciertos}/{len(evaluacion)}"


estrategias = {
    "A fijo 300": [t for d in docs for t in trocear_caracteres(d["texto"], 300)],
    "C fijo 300 + solape 60": [t for d in docs for t in trocear_caracteres(d["texto"], 300, 60)],
    "B párrafos": [t for d in docs for t in trocear_parrafos_simple(d["texto"])],
    "D secciones Markdown": [s["cuerpo"] for d in docs for s in secciones_markdown(d["texto"])],
    "E comun (todo junto)": [t["texto"] for t in trocear_documentos(docs, tamano=600, solapamiento=100)],
}

print(f"{'estrategia':24s} {'trozos':>6s} {'prom.':>6s} {'mín':>5s} {'máx':>5s} {'% limpio':>9s} "
      f"{'cód. separados':>15s} {'top-3':>6s}")
for nombre, trozos in estrategias.items():
    largos = [len(t) for t in trozos]
    limpio = 100 * sum(termina_limpio(t) for t in trozos) / len(trozos)
    print(f"{nombre:24s} {len(trozos):6d} {statistics.mean(largos):6.0f} {min(largos):5d} {max(largos):5d} {limpio:8.0f}% "
          f"{codigos_separados(trozos):11d} de 5 {aciertos_top3(trozos):>6s}")

# %%
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist([[len(t) for t in trozos] for trozos in estrategias.values()], bins=12, label=list(estrategias))
ax.set_xlabel("largo del trozo (caracteres)")
ax.set_ylabel("cantidad de trozos")
ax.set_title("¿De qué tamaño quedan los trozos con cada estrategia?")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(DIR_SALIDAS / "n4_largo_trozos.png", dpi=120)
plt.show()
print("Gráfico guardado en", DIR_SALIDAS / "n4_largo_trozos.png")

# %% [markdown]
# Cómo leer la tabla:
#
# - **A y C** dan trozos de largo parejo pero casi nunca terminan limpio: cortan frases.
# - **B** termina limpio mucho más seguido (los que no, son sobre todo títulos sueltos
#   como `## Limpieza diaria`), pero tiene trozos minúsculos y alguno enorme.
# - **D** respeta los temas, pero no controla el tamaño: si una sección fuera muy
#   larga, quedaría un trozo enorme.
# - **E** combina lo mejor: corta por secciones, agrupa párrafos hasta un máximo,
#   solapa los bordes y añade el encabezado contextual.
# - **Códigos separados y top-3** (medido con `bge-m3`): el corte fijo de 300 parte
#   2 de los 5 códigos de error y deja fuera del top-3 el trozo correcto en 2 de 19
#   preguntas (17/19); con solapamiento (C) el dato vuelve a quedar entero en *algún*
#   trozo y llega a 19/19, aunque los códigos siguen partidos en los bordes. B, D y E
#   no parten ningún código y aciertan 19/19. Con un corpus tan chico las
#   diferencias son pocas, pero ya se ven exactamente donde predice la teoría: en los bordes.
#
# ## 8. El dilema del tamaño
#
# ¿Trozos chicos o grandes? Ninguno gana siempre:
#
# ```
#   trozos CHICOS (≈150)                      trozos GRANDES (≈1500)
#   + búsqueda precisa                         + mucho contexto alrededor
#   - el dato puede quedar sin su contexto     - el dato se "diluye" entre otros temas
#   - más trozos que indexar                   - el prompt se llena de texto que sobra
# ```
#
# Probemos con tres tamaños. Para que el efecto se vea, aquí troceamos cada
# documento **completo** con `comun.trocear` (agrupa párrafos hasta `tamano`, sin
# mirar las secciones ni añadir encabezado). Para cada pregunta mostramos el trozo
# más parecido, su largo, cuántas secciones `##` mezcla y si contiene el dato.

# %%
from comun import trocear

casos = [
    ("¿Cuánto cuesta el Café Aurora?", "$3.900"),
    ("¿Qué significa el código de error E-47?", "caudalímetro"),
]
if USAR_EMBEDDINGS:
    for tamano in (150, 600, 1500):
        trozos = [t for d in docs for t in trocear(d["texto"], tamano=tamano, solapamiento=tamano // 6)]
        matriz = normalizar(embed(trozos))
        print(f"=== tamano={tamano}: {len(trozos)} trozos en total ===")
        for pregunta, dato in casos:
            sims = matriz @ normalizar(embed(pregunta)[0])
            mejor = trozos[int(sims.argmax())]
            tiene = "SÍ" if dato in mejor else "NO"
            print(f"  {pregunta}\n    mejor trozo: {len(mejor)} caracteres, mezcla {mejor.count('## ')} "
                  f"secciones, similitud {sims.max():.3f}, ¿contiene '{dato}'? {tiene}")
        print()
    chico = next(t for d in docs for t in trocear(d["texto"], 150, 25) if "$3.900" in t)
    grande = next(t for d in docs for t in trocear(d["texto"], 1500, 250) if "$3.900" in t)
    print(f"Trozo CHICO con el precio ({len(chico)} caracteres):\n{chico}\n")
    print(f"Trozo GRANDE con el precio ({len(grande)} caracteres, primeros 500):\n{grande[:500]} ...")
else:
    print("(Celda saltada: necesita embeddings)")

# %% [markdown]
# Observa que con trozos grandes el dato sigue estando, pero rodeado de muchas
# otras cosas (mira cuántas secciones mezcla). La similitud no siempre baja: en un
# documento corto y de un solo tema, como la carta, el trozo grande todavía "se
# parece" a la pregunta. Lo que sí empeora es el **ruido**: todo ese texto entra al
# prompt y el LLM tendrá que buscar la aguja en un pajar más grande. Con
# trozos chicos el dato aparece limpio, pero un trozo muy chico puede quedar sin
# su contexto (¿de qué bebida era ese precio?). El **encabezado contextual** y el
# **solapamiento** ayudan justamente a que los trozos chicos no pierdan contexto.
#
# Un punto de partida razonable para documentos como estos: **300-800 caracteres
# con 10-20 % de solapamiento**. En el nivel 5 aprenderás a *medir* cuál es mejor.
#
# ## 9. ¿Cuántos tokens mide un trozo de verdad?
#
# Hasta ahora usamos la regla del nivel 1: **1 token ≈ 4 caracteres**. Es una
# estimación. Cada modelo trae su propio **tokenizador** (su diccionario de pedazos
# de palabra), así que el mismo texto se convierte en una cantidad distinta de tokens
# según quién lo lea. Ollama nos dice la cifra exacta: en cada respuesta viene
# `prompt_eval_count`, la cantidad de tokens que el modelo leyó.
#
# Medimos trozos de 200, 500, 1000 y 2000 caracteres del corpus con los modelos que
# tengas instalados (para el LLM restamos los tokens fijos de su plantilla de chat).

# %%
if USAR_EMBEDDINGS:
    from comun import modelos_instalados
    from comun.config import MODELO_LLM
    from comun.llm import cliente_ollama

    instalados = {m.split(":")[0] for m in modelos_instalados()}
    lectores = [m for m in ("bge-m3", "nomic-embed-text", "all-minilm") if m in instalados]
    usar_llm = MODELO_LLM.split(":")[0] in instalados

    def tokens_embedding(modelo: str, texto: str) -> int:
        return cliente_ollama.embed(model=modelo, input=[texto]).prompt_eval_count

    def tokens_llm(texto: str) -> int:
        r = cliente_ollama.chat(model=MODELO_LLM, messages=[{"role": "user", "content": texto}],
                                options={"num_predict": 1})
        return r.prompt_eval_count

    if usar_llm:
        plantilla = tokens_llm("")  # tokens que agrega la plantilla de chat aunque el mensaje esté vacío
    columnas = lectores + ([MODELO_LLM] if usar_llm else [])
    print(f"{'caracteres':>10s} {'regla /4':>9s} " + " ".join(f"{c:>17s}" for c in columnas))
    for n in (200, 500, 1000, 2000):
        texto = todo_el_corpus[:n]
        cifras = [tokens_embedding(m, texto) for m in lectores]
        if usar_llm:
            cifras.append(tokens_llm(texto) - plantilla)
        print(f"{n:10d} {n // 4:9d} " + " ".join(f"{c:17d}" for c in cifras))

    from comun.config import DIR_DATOS

    archivo_tok = DIR_DATOS / "modelos" / "tokenizer_bge_m3.json"
    if archivo_tok.exists():
        from tokenizers import Tokenizer

        tokenizador = Tokenizer.from_file(str(archivo_tok))  # el mismo diccionario que usa bge-m3
        piezas = tokenizador.encode("¿Cuánto cuesta el Café Aurora?").tokens
        print(f"\nAsí corta bge-m3 una pregunta ({len(piezas)} tokens, con los dos especiales de inicio y fin):\n{piezas}")
else:
    print("(Celda saltada: necesita Ollama)")

# %% [markdown]
# Qué observar (cifras medidas en esta máquina):
#
# - Con `bge-m3` la regla de 4 caracteres acierta casi justo (500 caracteres → 129
#   tokens). `gemma3` queda cerca (126). `nomic-embed-text` corta en pedazos más
#   chicos: los mismos 500 caracteres son **157** tokens (≈ 3,2 caracteres por token).
# - Mira la columna de `all-minilm` en 1000 y 2000 caracteres: se queda clavada en
#   **256**. Ese modelo solo lee 256 tokens; **el resto del trozo se ignora sin aviso**.
#   Un trozo de 2000 caracteres embebido con él solo "cuenta" su primer cuarto.
# - Conclusión: el tamaño del trozo se decide en caracteres por comodidad, pero el
#   límite real está en **tokens del modelo que vas a usar**. Mídelo una vez.
#
# ## 10. Si haces esto → pasa esto: trozos basura
#
# Al cargar documentos reales aparecen trozos que no dicen nada: líneas vacías,
# `...`, un emoji, un número de página. ¿Qué hace el modelo de embeddings con ellos?
# ¿Da error? ¿Devuelve un vector de ceros? Probémoslo.

# %%
basura = ["", " ", "ok", "...", "☕", "12345", "Página 3 de 10"]
if USAR_EMBEDDINGS:
    trozos_reales = [t["texto"] for t in trocear_documentos(docs)]
    matriz_reales = normalizar(embed(trozos_reales))
    vectores_basura = []
    print(f"{'texto':18s} {'resultado':10s} {'dims':>5s} {'norma':>6s} {'tokens':>6s} {'mejor score':>12s} {'trozos > 0.5':>13s}")
    for t in basura:
        try:
            r = cliente_ollama.embed(model=MODELO_EMBEDDINGS, input=[t])
        except Exception as error:  # noqa: BLE001
            print(f"{t!r:18s} ERROR: {error}")
            continue
        v = np.array(r.embeddings[0], dtype=np.float32)
        vectores_basura.append(v)
        sims = matriz_reales @ (v / np.linalg.norm(v))
        print(f"{t!r:18s} {'vector':10s} {len(v):5d} {np.linalg.norm(v):6.3f} {r.prompt_eval_count:6d} "
              f"{sims.max():12.3f} {int((sims > 0.5).sum()):6d} de {len(trozos_reales)}")
    print("\nSimilitud entre los textos basura (todos contra todos):")
    m = normalizar(np.array(vectores_basura)) @ normalizar(np.array(vectores_basura)).T
    print(" " * 18 + "".join(f"{t!r:>9.8s}" for t in basura))
    for t, fila in zip(basura, m):
        print(f"{t!r:18s}" + "".join(f"{x:9.2f}" for x in fila))
else:
    print("(Celda saltada: necesita embeddings)")

# %% [markdown]
# Lo sorprendente: **ninguno da error**. Incluso el texto vacío `""` recibe un vector
# de 1024 números con norma 1 (los 2 tokens que ves son los especiales de inicio y
# fin que el modelo agrega siempre). `""` y `" "` dan el mismo vector: es el
# "significado de nada". El peligro es que el fallo es **silencioso**: esos vectores
# quedan en la base y compiten en cada búsqueda. Fíjate en el emoji ☕: en este
# corpus de cafetería supera 0.5 de similitud con 6 trozos reales. Y mira la columna
# "mejor score" de la **consulta vacía**: ≈ 0.49, por encima del umbral de 0.40 que
# usaremos en la lección 5. Si alguien envía una pregunta vacía, el umbral **no** la
# detiene: el RAG buscaría y respondería algo al azar.
#
# Dos defensas sencillas:
#
# 1. **Filtrar antes de indexar**: descartar trozos con muy pocas letras (números de
#    página, separadores, emojis sueltos).
# 2. **Validar la consulta**: si la pregunta está vacía, ni la conviertas en vector;
#    pide que escriba algo.

# %%
def es_trozo_util(texto: str, minimo_letras: int = 20) -> bool:
    """Un trozo vale la pena si tiene al menos `minimo_letras` letras (no solo números ni signos)."""
    return sum(c.isalpha() for c in texto) >= minimo_letras


def validar_pregunta(pregunta: str) -> str | None:
    """Devuelve un mensaje de error si la pregunta no sirve, o None si está bien."""
    if not pregunta.strip():
        return "Escribe una pregunta: una consulta vacía devolvería trozos al azar."
    return None


candidatos = basura + ["Leche de avena, almendra o coco: $400 adicionales."]
print("Filtro antes de indexar:")
for t in candidatos:
    print(f"  {'SE QUEDA ' if es_trozo_util(t) else 'DESCARTADO'}  {t!r}")
print("\nValidar la consulta '   ':", validar_pregunta("   "))

# %% [markdown]
# ## 11. Esto ya está en `comun`
#
# - `comun.trocear(texto, tamano, solapamiento)`: agrupa párrafos y solapa.
# - `comun.trocear_markdown(doc)`: secciones + encabezado contextual + metadatos.
# - `comun.trocear_documentos(docs)`: lo aplica a una lista de documentos.
#
# Mira un trozo tal como lo usaremos en las próximas lecciones:

# %%
trozo = next(t for t in trocear_markdown(manual) if t["seccion"] == "Servicio técnico")
for clave, valor in trozo.items():
    print(f"{clave:8s}: {valor!r}")

# %% [markdown]
# ---
# ## 🔎 Profundizar A (opcional): ¿cómo trocear una tabla?
#
# La carta tiene una tabla de precios. Una tabla es delicada: el dato útil es la
# **pareja** "bebida ↔ precio", y esa pareja vive en una fila. Probamos la tabla
# "Cafés clásicos" escrita de cuatro formas y, para cada una, medimos:
#
# - en qué puesto queda el trozo con el precio y su score (coseno con la pregunta);
# - si el LLM, leyendo los 3 mejores trozos, responde la **cifra exacta**.
#
# | formato | cómo queda | trozos |
# |---|---|---|
# | aplanada (como sale de muchos PDF) | `Bebida Espresso Americano ... Precio $1.800 $2.200 ...` | 1 |
# | Markdown | `\| Espresso \| $1.800 \|` ... | 1 |
# | fila como frase | `En Nébula Café, el Espresso cuesta $1.800.` | 1 por fila |
# | fila con encabezado | `Carta de Nébula Café — Cafés clásicos` + `Bebida: Espresso \| Precio: $1.800` | 1 por fila |
#
# El resto del corpus se queda igual (trozos de `comun`), así la tabla compite con todo lo demás.

# %%
from comun import chat, modelos_instalados
from comun.config import MODELO_LLM

menu_texto = por_fuente["menu.md"]["texto"]
tabla = menu_texto[menu_texto.index("| Bebida") : menu_texto.index("## Bebidas de autor")].strip()
pares = [[celda.strip() for celda in fila.strip("|").split("|")] for fila in tabla.splitlines()[2:]]
formatos_tabla = {
    "aplanada": ["Bebida " + " ".join(b for b, _ in pares) + " Precio " + " ".join(p for _, p in pares)],
    "Markdown": [tabla],
    "fila como frase": [f"En Nébula Café, el {b} cuesta {p}." for b, p in pares],
    "fila con encabezado": [f"Carta de Nébula Café — Cafés clásicos\nBebida: {b} | Precio: {p}" for b, p in pares],
}
preguntas_tabla = [("¿Cuánto cuesta un flat white?", "$3.100"), ("¿Qué precio tiene el cortado?", "$2.300"),
                   ("¿Cuánto vale un americano?", "$2.200"), ("¿Cuánto cuesta un latte?", "$3.000"),
                   ("¿Cuánto cuesta un capuccino?", "$2.900")]
SISTEMA_TABLA = ("Responde SOLO con la información del CONTEXTO, con la cifra exacta. "
                 "Si no está, responde: No lo encuentro.")
hay_llm = USAR_EMBEDDINGS and any(m.split(":")[0] == MODELO_LLM.split(":")[0] for m in modelos_instalados())

if hay_llm:
    resto = [t["texto"] for t in trocear_documentos(docs) if t["seccion"] != "Cafés clásicos"]
    print(f"{'formato':20s} {'puesto prom.':>12s} {'score prom.':>11s} {'cifra exacta':>13s}   ejemplo de respuesta")
    for nombre, piezas in formatos_tabla.items():
        textos = piezas + resto
        matriz = normalizar(embed(textos))
        puestos, scores, correctas, ejemplo = [], [], 0, ""
        for pregunta, cifra in preguntas_tabla:
            sims = matriz @ normalizar(embed(pregunta))[0]
            orden = np.argsort(-sims)
            puesto = next(r for r, i in enumerate(orden, start=1) if cifra in textos[i])
            puestos.append(puesto)
            scores.append(float(sims[orden[puesto - 1]]))
            contexto = "\n\n".join(f"[{j}] {textos[i]}" for j, i in enumerate(orden[:3], start=1))
            respuesta = chat([{"role": "system", "content": SISTEMA_TABLA},
                              {"role": "user", "content": f"CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}"}],
                             temperatura=0)
            correctas += cifra in respuesta
            if pregunta == preguntas_tabla[0][0]:
                ejemplo = f"flat white -> {respuesta.strip()[:40]!r} (correcto: {cifra})"
        print(f"{nombre:20s} {statistics.mean(puestos):12.1f} {statistics.mean(scores):11.3f} "
              f"{correctas:9d} de {len(preguntas_tabla)}   {ejemplo}")
else:
    print(f"(Bloque saltado: necesita Ollama con {MODELO_EMBEDDINGS} y {MODELO_LLM})")

# %% [markdown]
# Lo que se midió en esta máquina (`bge-m3` + `gemma3:4b`, temperatura 0):
#
# - **La búsqueda encuentra la tabla en los cuatro formatos** (puesto 1 siempre):
#   la recuperación no es el problema.
# - **La tabla aplanada engaña al LLM**: los nombres quedan en un lado y los precios
#   en otro, y el modelo tiene que "contar" posiciones. Acertó solo **1 de 5** cifras
#   (para el flat white dijo $2.900). Es un **fallo de generación causado por el formato**.
# - Markdown y las dos versiones por fila aciertan **5 de 5**.
# - "Fila como frase" logra el score promedio más alto (≈ 0.72, contra ≈ 0.58 de
#   Markdown y ≈ 0.60 de "fila con encabezado"): una frase completa se parece más a
#   una pregunta que una celda suelta.
#
# Regla práctica: **nunca separes una celda de su encabezado**. Si tu extractor de
# PDF aplana tablas, conviértelas a Markdown o a una frase por fila antes de trocear.
#
# ---
# ## 🔎 Profundizar B (opcional): el trozo demasiado largo
#
# ¿Qué le pasa al embedding de un trozo **muy** largo? Escondemos una frase clave
# al final de N párrafos de relleno y medimos:
#
# - el **coseno** entre el trozo y una pregunta sobre la frase clave;
# - `prompt_eval_count`: cuántos tokens leyó de verdad el modelo.
#
# Después repetimos con la frase **al inicio**, y probamos `truncate=False`.

# %%
relleno = ("La cafetería abre temprano y el equipo prepara las mesas, revisa la vitrina, "
           "ordena las tazas y comprueba que la música ambiental esté a un volumen agradable. ")
clave = "El código secreto de la caja fuerte del local de Quilpué es 4471."
pregunta_clave = "¿Cuál es el código de la caja fuerte de Quilpué?"

if USAR_EMBEDDINGS:
    vq = normalizar(embed(pregunta_clave))[0]
    print(f"{'N párrafos':>10s} {'caracteres':>10s} {'tokens reales':>14s} {'leídos':>7s} "
          f"{'coseno (al final)':>18s} {'coseno (al inicio)':>19s}")
    for n in (0, 5, 20, 50, 100, 200):
        al_final, al_inicio = relleno * n + clave, clave + " " + relleno * n
        r_final = cliente_ollama.embed(model=MODELO_EMBEDDINGS, input=[al_final])
        r_inicio = cliente_ollama.embed(model=MODELO_EMBEDDINGS, input=[al_inicio])
        reales = len(al_final) // 4  # estimación; la cifra exacta la da el tokenizador (sección 9)
        if archivo_tok.exists():
            reales = len(tokenizador.encode(al_final).ids)
        cos_f = float(normalizar(np.array(r_final.embeddings))[0] @ vq)
        cos_i = float(normalizar(np.array(r_inicio.embeddings))[0] @ vq)
        print(f"{n:10d} {len(al_final):10d} {reales:14d} {r_final.prompt_eval_count:7d} {cos_f:18.3f} {cos_i:19.3f}")
    try:
        cliente_ollama.embed(model=MODELO_EMBEDDINGS, input=[relleno * 200 + clave], truncate=False)
        print("\ntruncate=False: no hubo error (tu Ollama acepta más tokens).")
    except Exception as error:  # noqa: BLE001
        print(f"\ntruncate=False con 200 párrafos -> ERROR: {error}")
else:
    print("(Bloque saltado: necesita embeddings)")

# %% [markdown]
# Cómo leer la tabla (cifras de esta máquina):
#
# - **Dilución**: sin relleno el coseno es ≈ 0.80; con 5 párrafos de relleno cae a
#   ≈ 0.57 y sigue bajando despacio (≈ 0.54 con 50 párrafos). El vector es un
#   promedio y la frase clave pesa cada vez menos.
# - **Recorte silencioso**: desde 100 párrafos el texto tiene más de 4000 tokens, pero
#   la columna "leídos" se clava en **2048** (el tope con que Ollama carga `bge-m3`
#   en esta instalación; el modelo admite hasta 8192). Todo lo que pasa de ahí **se
#   tira sin aviso**, y con él la frase clave: el coseno cae a ≈ 0.33, nivel de
#   "pregunta fuera de tema".
# - **Al inicio** la frase sobrevive al recorte (≈ 0.68 en todos los casos).
# - `truncate=False` le pide a Ollama que **falle** en vez de recortar: obtienes un
#   error claro (`the input length exceeds the context length`) en lugar de un
#   vector equivocado. En una ingesta seria es preferible el error.
#
# Moraleja: un trozo de 600 caracteres (~150 tokens) está lejísimos de ese límite.
# El problema aparece cuando alguien indexa documentos **enteros** sin trocear.
#
# ---
# ## 🔎 Profundizar C (opcional): chunking semántico
#
# Todas nuestras estrategias cortan por **forma** (caracteres, líneas en blanco,
# títulos). El *chunking semántico* corta por **significado**: separa el texto en
# frases, calcula el embedding de cada una y corta donde dos frases seguidas se
# parecen poco (ahí "cambia el tema").
#
# ```
#   frase 1 ─0.76─ frase 2 ─0.48─ frase 3 ─0.40─ frase 4 ...
#                                         ▲ coseno bajo: aquí se corta
# ```
#
# ¿Dónde está el límite de "poco"? Usamos un **percentil** de todas las similitudes:
# con el percentil 25, se corta en el 25 % de los pares menos parecidos. Lo probamos
# con `preguntas_frecuentes.md` **sin sus títulos** (como si fuera un texto sin
# estructura) y comprobamos si los cortes caen donde de verdad cambia la pregunta.

# %%
import time

faq = por_fuente["preguntas_frecuentes.md"]["texto"]
frases, seccion_de = [], []
seccion_actual = None
for linea in faq.splitlines():
    linea = linea.strip()
    if linea.startswith("## "):
        seccion_actual = linea[3:]
    elif linea and not linea.startswith("# "):
        for f in re.split(r"(?<=[.!?])\s+", linea):
            if f.strip():
                frases.append(f.strip())
                seccion_de.append(seccion_actual)
cambios_reales = {i for i in range(1, len(frases)) if seccion_de[i] != seccion_de[i - 1]}
print(f"{len(frases)} frases, {len(cambios_reales)} cambios reales de sección.")


def trozos_que_mezclan(grupos: list[list[int]]) -> int:
    return sum(len({seccion_de[i] for i in g}) > 1 for g in grupos)


if USAR_EMBEDDINGS:
    inicio = time.perf_counter()
    v_frases = normalizar(embed(frases))
    t_semantico = time.perf_counter() - inicio
    sims_consecutivas = np.array([v_frases[i] @ v_frases[i + 1] for i in range(len(frases) - 1)])

    print(f"\n{'método':22s} {'trozos':>6s} {'cortes en un cambio real':>25s} {'trozos que mezclan temas':>25s} {'tiempo':>9s}")
    for p in (10, 25, 50):
        umbral = np.percentile(sims_consecutivas, p)
        cortes = [i + 1 for i, s in enumerate(sims_consecutivas) if s < umbral]
        limites = [0] + cortes + [len(frases)]
        grupos = [list(range(a, b)) for a, b in zip(limites, limites[1:])]
        aciertos = len(set(cortes) & cambios_reales)
        print(f"{'semántico p' + str(p) + f' (<{umbral:.2f})':22s} {len(grupos):6d} {aciertos:14d} de {len(cambios_reales)} "
              f"({len(cortes)} cortes) {trozos_que_mezclan(grupos):12d} {t_semantico:8.2f}s")

    texto_sin_titulos = "\n\n".join(" ".join(frases[i] for i in range(len(frases)) if seccion_de[i] == s)
                                    for s in dict.fromkeys(seccion_de))
    inicio = time.perf_counter()
    fijos = trocear(texto_sin_titulos, tamano=600, solapamiento=0)
    t_fijo = time.perf_counter() - inicio
    grupos_fijos = [[i for i, f in enumerate(frases) if f in t] for t in fijos]
    print(f"{'fijo 600 (párrafos)':22s} {len(fijos):6d} {'-':>25s} {trozos_que_mezclan(grupos_fijos):25d} {t_fijo:8.4f}s")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(range(1, len(frases)), sims_consecutivas, marker="o", color="#6b4f9e", label="coseno frase i-1 / frase i")
    for p, estilo in ((10, ":"), (25, "--"), (50, "-.")):
        ax.axhline(np.percentile(sims_consecutivas, p), linestyle=estilo, color="gray", label=f"percentil {p}")
    for i in sorted(cambios_reales):
        ax.axvline(i, color="#e07a5f", alpha=0.3)
    ax.set_xlabel("posición de la frase (líneas naranjas = cambio real de pregunta)")
    ax.set_ylabel("coseno con la anterior")
    ax.set_title("Chunking semántico: se corta donde la curva baja del umbral")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(DIR_SALIDAS / "n4_chunking_semantico.png", dpi=120)
    plt.show()
    print("Gráfico guardado en", DIR_SALIDAS / "n4_chunking_semantico.png")
else:
    print("(Bloque saltado: necesita embeddings)")

# %% [markdown]
# Qué observar:
#
# - **Percentil 10** (medido: 3 cortes, 1 de 7 en un cambio real): muy pocos cortes;
#   quedan trozos grandes que mezclan varias preguntas.
# - **Percentil 25** (6 cortes, 3 aciertos) y **percentil 50** (11 cortes, 5 aciertos):
#   más cortes aciertan más cambios reales, pero también cortan *dentro* de una misma
#   respuesta (en p50, 6 de los 11 cortes caen a mitad de una respuesta).
# - El corte fijo de 600 sobre el mismo texto sin títulos deja 4 trozos y **los 4**
#   mezclan preguntas distintas: sin títulos, cortar por forma no sabe dónde cambia el tema.
# - **El costo**: hay que calcular un embedding **por frase** antes de trocear
#   (décimas de segundo aquí, horas en un corpus grande), contra microsegundos del
#   corte fijo. Y el resultado depende del umbral, que hay que ajustar a mano.
# - Cuando el documento **ya tiene estructura** (títulos `##`), cortar por secciones
#   es gratis y exacto. El chunking semántico vale la pena en textos largos y sin
#   estructura (transcripciones, actas, correos).

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. En la sección 2 cambia `120` por `200`. ¿Sigue quedando algún código de error
#    separado de su explicación?
# 2. En la sección 6 prueba otra pregunta que **no** mencione la máquina, como
#    "¿Cada cuánto se remojan los portafiltros?". ¿El encabezado ayuda igual?
# 3. En la sección 8 agrega el caso `("¿Cuántos días de vacaciones tengo?", "15 días hábiles")`.
# 4. En la tabla de la sección 7 agrega la estrategia `"E sin solape"` con
#    `trocear_documentos(docs, tamano=600, solapamiento=0)` y compara.
#
# ## ✅ Autoevaluación rápida
#
# 1. Da las dos razones para trocear documentos antes de indexarlos.
# 2. ¿Qué problema resuelve el solapamiento y cuál es su costo?
# 3. ¿Por qué el encabezado contextual mejora la búsqueda de un trozo corto?
#
# <details><summary>Respuestas</summary>
#
# 1. El límite (y costo) del contexto del LLM, y la precisión: un trozo de un solo
#    tema da un embedding nítido; un documento entero da un vector "promedio".
# 2. Evita que la información del borde quede partida y sin contexto. Costo: más
#    trozos, texto duplicado y más embeddings que calcular y guardar.
# 3. Porque añade palabras clave del tema (documento y sección) que el trozo no
#    tenía, así su embedding se parece más a preguntas sobre ese tema.
#
# </details>
