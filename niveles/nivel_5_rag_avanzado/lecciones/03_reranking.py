# %% [markdown]
# # Lección 3 · Reranking con un LLM juez y umbral de score
#
# **Objetivo:** aprender dos filtros que se aplican **después** de buscar:
# 1. Un **umbral de score** para que el RAG diga "no lo sé" ante preguntas fuera de dominio.
# 2. Un **reranker**: un modelo más fino que reordena los candidatos. Usaremos el LLM local como juez
#    de relevancia.
#
# **Tiempo estimado:** 50 minutos.
#
# **Necesitas encendido:** Ollama (con `bge-m3` y el LLM del curso, `gemma3:4b`) y Qdrant.
# Si el LLM no está instalado, la parte de umbral funciona igual y la de reranking se salta con un aviso.

# %%
import json
import re
import sys

import matplotlib.pyplot as plt

from comun import cargar_documentos, chat, modelos_instalados, trocear_documentos
from comun.config import ARCHIVO_EVALUACION, DIR_SALIDAS, MODELO_EMBEDDINGS, MODELO_LLM


def comprobar_servicios() -> bool:
    """Comprueba Ollama y Qdrant. Devuelve True si además está instalado el LLM del curso."""
    try:
        modelos = modelos_instalados()
    except Exception:
        print("❌ No puedo conectar con Ollama. Ábrelo (o ejecuta `ollama serve`) y vuelve a correr la lección.")
        sys.exit(1)
    if not any(m.split(":")[0] == MODELO_EMBEDDINGS.split(":")[0] for m in modelos):
        print(f"❌ Falta el modelo de embeddings. Ejecuta: ollama pull {MODELO_EMBEDDINGS}")
        sys.exit(1)
    try:
        from comun.base_vectorial import cliente_qdrant

        cliente_qdrant().get_collections()
    except Exception:
        print("❌ No puedo conectar con Qdrant. Desde la raíz del curso ejecuta: docker compose up -d")
        sys.exit(1)
    hay_llm = any(m == MODELO_LLM or m == f"{MODELO_LLM}:latest" for m in modelos)
    if hay_llm:
        print(f"✅ Ollama, Qdrant y el LLM '{MODELO_LLM}' están listos.")
    else:
        print(f"⚠️ Ollama y Qdrant listos, pero falta el LLM '{MODELO_LLM}' (ollama pull {MODELO_LLM}). "
              "Se saltarán las celdas que lo usan.")
    return hay_llm


HAY_LLM = comprobar_servicios()

from comun.base_vectorial import buscar, indexar

COLECCION = "n5_c600"
trozos = trocear_documentos(cargar_documentos(), tamano=600, solapamiento=100)
indexar(trozos, coleccion=COLECCION, recrear=True)
evaluacion = json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
dentro = [q for q in evaluacion if not q.get("fuera_de_dominio")]
print(f"Colección '{COLECCION}' lista con {len(trozos)} trozos.")

# %% [markdown]
# ## Parte 1 · El umbral de score
#
# La búsqueda siempre devuelve k trozos, aunque la pregunta no tenga nada que ver con Nébula Café.
# Idea: si el **mejor** score (coseno) es menor que un umbral, respondemos "No lo encuentro en los
# documentos" sin llamar al LLM.
#
# Para elegir el umbral necesitamos **datos**: los scores top-1 de preguntas dentro de dominio
# (las 19 del conjunto) y de varias preguntas fuera de dominio. Incluimos a propósito dos "tramposas"
# que mencionan lugares reales de la empresa (Barrio Italia, Valparaíso) pero preguntan otra cosa.

# %%
preguntas_fuera = [
    "¿Cuál es la capital de Francia?",
    "¿Quién ganó el Mundial de fútbol de 2014?",
    "¿Cómo se cambia el aceite de un auto?",
    "Recomiéndame una película de terror",
    "¿Cuántos habitantes tiene Japón?",
    "¿Cuál es el horario de la farmacia de Barrio Italia?",  # tramposa: menciona un local real
    "¿Qué tiempo hará mañana en Valparaíso?",  # tramposa: menciona una ciudad real
]

top1_dentro = {q["pregunta"]: buscar(q["pregunta"], k=1, coleccion=COLECCION)[0]["score"] for q in dentro}
top1_fuera = {p: buscar(p, k=1, coleccion=COLECCION)[0]["score"] for p in preguntas_fuera}

print("Scores top-1 FUERA de dominio (de mayor a menor):")
for p, s in sorted(top1_fuera.items(), key=lambda x: -x[1]):
    print(f"   {s:.3f}  {p}")
print("\nLos 5 scores top-1 más BAJOS dentro de dominio:")
for p, s in sorted(top1_dentro.items(), key=lambda x: x[1])[:5]:
    print(f"   {s:.3f}  {p}")

# %% [markdown]
# Ahora probamos varios umbrales y contamos dos tipos de error:
# - **Rechazo falso:** una pregunta válida que el sistema rechaza ("no lo sé" cuando sí sabía).
# - **Fuga:** una pregunta de fuera que el sistema deja pasar (y el LLM podría inventar).

# %%
print(f"{'umbral':>7}{'rechazos falsos':>17}{'fugas':>7}")
mejor_umbral, menor_error = None, None
for i in range(25, 61, 5):
    umbral = i / 100
    rechazos = sum(s < umbral for s in top1_dentro.values())
    fugas = sum(s >= umbral for s in top1_fuera.values())
    print(f"{umbral:>7.2f}{rechazos:>17}{fugas:>7}")
    if menor_error is None or rechazos + fugas < menor_error:
        mejor_umbral, menor_error = umbral, rechazos + fugas
print(f"\nUmbral con menos errores totales en estos datos: {mejor_umbral:.2f} ({menor_error} errores)")

# %%
DIR_SALIDAS.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.scatter(list(top1_dentro.values()), [1] * len(top1_dentro), label="dentro de dominio", marker="o")
ax.scatter(list(top1_fuera.values()), [0] * len(top1_fuera), label="fuera de dominio", marker="x", color="red")
ax.axvline(mejor_umbral, linestyle="--", color="gray", label=f"umbral {mejor_umbral:.2f}")
ax.set_yticks([0, 1], ["fuera", "dentro"])
ax.set_xlabel("score coseno del mejor trozo")
ax.set_ylim(-0.5, 1.5)
ax.legend(loc="lower right", fontsize=8)
ax.set_title("¿Dónde poner el umbral?")
ruta = DIR_SALIDAS / "n5_umbral.png"
fig.savefig(ruta, dpi=120, bbox_inches="tight")
plt.show()
print("Gráfico guardado en", ruta)

# %% [markdown]
# Lo que muestran los datos:
# - Las preguntas claramente ajenas ("capital de Francia", "Japón") quedan muy abajo: el umbral las corta.
# - Las **tramposas** (y alguna rara como "aceite de un auto") se mezclan con las válidas: ningún umbral
#   separa perfecto. Un umbral alto rechazaría preguntas legítimas como "¿En qué fecha nació la empresa?".
# - Conclusión: el umbral es un **primer filtro barato**, no una solución perfecta. Por eso el prompt del
#   nivel 4 también le pide al LLM responder "No lo encuentro en los documentos" si el contexto no sirve.
#
# Así se usa en código (lo programarás en el ejercicio 5.3):

# %%
def es_fuera_de_dominio(resultados: list[dict], umbral: float) -> bool:
    return not resultados or max(t["score"] for t in resultados) < umbral


for p in ["¿Cuánto cuesta el Café Aurora?", "¿Cuál es la capital de Francia?"]:
    res = buscar(p, k=4, coleccion=COLECCION)
    decision = "NO LO SÉ (fuera de dominio)" if es_fuera_de_dominio(res, mejor_umbral) else "responder con el LLM"
    print(f"{p:<36} mejor score {res[0]['score']:.3f} → {decision}")

# %% [markdown]
# ## Parte 2 · Reranking con un LLM como juez
#
# La búsqueda vectorial compara **dos vectores calculados por separado** (el de la pregunta y el del trozo).
# Un reranker **lee la pregunta y el trozo juntos**, así que entiende mejor si el trozo de verdad responde.
# Es más lento, por eso solo se aplica a unos pocos candidatos.
#
# ```
# pregunta ──► búsqueda (rápida) ──► 8 candidatos ──► LLM juez puntúa cada uno 0-10 ──► reordenar
# ```
#
# En producción se suelen usar **cross-encoders** como `bge-reranker`: modelos pequeños entrenados solo
# para puntuar relevancia, mucho más rápidos que un LLM. Ollama no los sirve directamente, así que aquí
# usamos el LLM del curso con un prompt de juez.

# %%
PROMPT_JUEZ = """Eres un juez de relevancia para un buscador.
Pregunta: {pregunta}

Trozo de documento:
\"\"\"{texto}\"\"\"

¿Cuánto ayuda este trozo a responder la pregunta? Responde SOLO con un número entero del 0 al 10
(0 = no tiene nada que ver, 10 = contiene la respuesta exacta). No escribas nada más."""


def puntuar_relevancia(pregunta: str, texto: str) -> int:
    """Le pide al LLM un número de 0 a 10. Si no responde un número, devuelve 0."""
    respuesta = chat([{"role": "user", "content": PROMPT_JUEZ.format(pregunta=pregunta, texto=texto)}], temperatura=0.0)
    numero = re.search(r"\d+", respuesta)
    return min(int(numero.group()), 10) if numero else 0


def reranquear(pregunta: str, candidatos: list[dict]) -> list[dict]:
    puntuados = [{**t, "relevancia": puntuar_relevancia(pregunta, t["texto"])} for t in candidatos]
    return sorted(puntuados, key=lambda t: -t["relevancia"])  # sorted es estable: los empates mantienen el orden


def es_relevante(trozo: dict, item: dict) -> bool:
    return trozo["fuente"] == item["fuente"] and item["debe_contener"] in trozo["texto"]


# %% [markdown]
# Probemos con las preguntas cuyo trozo correcto **no** salió primero en la lección 1, más una consulta
# de solo un código ("NB-2207"), donde vimos que la búsqueda vectorial se confunde.

# %%
if HAY_LLM:
    casos = [q for q in dentro if not es_relevante(buscar(q["pregunta"], k=1, coleccion=COLECCION)[0], q)]
    casos.append({"id": "extra", "pregunta": "NB-2207", "fuente": "maquina_vesta_3000.md", "debe_contener": "NB-2207"})
    print(f"Preguntas a reranquear: {len(casos)} (8 candidatos cada una → {8 * len(casos)} llamadas al LLM)\n")
    rr_antes, rr_despues = [], []
    for q in casos:
        candidatos = buscar(q["pregunta"], k=8, coleccion=COLECCION)
        nuevos = reranquear(q["pregunta"], candidatos)
        pos_antes = next((i for i, t in enumerate(candidatos, 1) if es_relevante(t, q)), None)
        pos_despues = next((i for i, t in enumerate(nuevos, 1) if es_relevante(t, q)), None)
        rr_antes.append(1 / pos_antes if pos_antes else 0)
        rr_despues.append(1 / pos_despues if pos_despues else 0)
        print(f"{q['pregunta']}")
        print(f"   posición del trozo correcto: antes {pos_antes} → después del reranking {pos_despues}")
        relevancia_por_id = {t["id"]: t["relevancia"] for t in nuevos}
        print(f"   puntajes del juez (en el orden original de la búsqueda): {[relevancia_por_id[c['id']] for c in candidatos]}")
    print(f"\nMRR en estos casos difíciles: antes {sum(rr_antes) / len(rr_antes):.2f} → después {sum(rr_despues) / len(rr_despues):.2f}")
else:
    print("(Se salta el reranking porque falta el LLM.)")

# %% [markdown]
# **Mira los puntajes con ojo crítico, no solo el MRR final.** En las preguntas del Eclipse y del soporte,
# el juez le da al trozo correcto un puntaje claramente mayor que al resto: ahí el reranking sí "entiende".
# Pero en la consulta "NB-2207" es probable que veas **varios trozos empatados** con el mismo puntaje alto
# (8 o 9). Cuando hay empate, `sorted` conserva el orden de la búsqueda, y el trozo correcto puede quedar
# primero en parte por suerte del desempate, no porque el juez lo distinga. Con solo 3 preguntas, un
# MRR que "sube a 1.00" no prueba que el reranker sea perfecto: es una pista que habría que confirmar con
# más preguntas (justo lo que harías en un experimento A/B).

# %% [markdown]
# ## Parte 3 · El puntaje del reranker como detector de "fuera de dominio"
#
# El coseno no separaba bien las preguntas tramposas. ¿Y el juez? Para cada pregunta pedimos que puntúe
# los 3 mejores trozos y nos quedamos con el puntaje **máximo**. Son unas 80 llamadas cortas al LLM.

# %%
if HAY_LLM:
    def mejor_relevancia(pregunta: str) -> int:
        return max(puntuar_relevancia(pregunta, t["texto"]) for t in buscar(pregunta, k=3, coleccion=COLECCION))

    juez_dentro = [mejor_relevancia(q["pregunta"]) for q in dentro]
    juez_fuera = {p: mejor_relevancia(p) for p in preguntas_fuera}
    print("Puntaje máximo del juez (0-10) en preguntas FUERA de dominio:")
    for p, s in juez_fuera.items():
        print(f"   {s:>2}  {p}")
    print(f"\nDentro de dominio: mínimo {min(juez_dentro)}, promedio {sum(juez_dentro) / len(juez_dentro):.1f}, máximo {max(juez_dentro)}")
    print("Si el juez separa mejor que el coseno, su puntaje es mejor candidato para el umbral (¡aunque cuesta llamadas al LLM!).")
else:
    print("(Se salta esta parte porque falta el LLM.)")

# %% [markdown]
# Resumen de la lección:
#
# | Filtro | Costo | Qué resuelve | Límite |
# |---|---|---|---|
# | Umbral sobre el coseno | casi gratis | descarta preguntas claramente ajenas | las preguntas "cercanas" se cuelan |
# | Reranker (LLM o cross-encoder) | 1 llamada por candidato | mejora el orden (sube el MRR) y separa mejor lo relevante | más lento; el juez puede equivocarse |
#
# Recuerda: el puntaje RRF de la búsqueda híbrida **no** sirve para el umbral (mide posiciones, no parecido).
# Con híbrida, el umbral se aplica al coseno del candidato vectorial o al puntaje del reranker.

# %% [markdown]
# ## Parte 4 · Que el juez conteste en un formato que el programa entienda
#
# Nuestro juez responde "un número" y lo sacamos con una expresión regular (`re.search(r"\d+", ...)`).
# Funciona... mientras el modelo obedezca. En cuanto le pides **una justificación** (útil para revisar sus
# notas), el número queda mezclado con texto y la regex puede pescar otro número ("el trozo menciona
# $3.900" → 3). Hay tres formas de pedir la respuesta:
#
# | Forma | Qué garantiza Ollama | Qué NO garantiza |
# |---|---|---|
# | texto libre + regex | nada | que aparezca "Puntaje: N", ni dónde |
# | `format="json"` | que la salida sea **JSON válido** | qué claves trae ni de qué tipo son |
# | `format={esquema JSON}` | JSON válido **con las claves y tipos del esquema** | que el valor tenga sentido |
#
# El **esquema** (*JSON Schema*, un estándar para describir la forma de un JSON) se le pasa a Ollama, que
# **restringe la generación token a token** para que la salida encaje: el modelo literalmente no puede
# escribir una clave que no esté en el esquema. Lo medimos en **50 pares** (10 preguntas × 5 candidatos).

# %%
ESQUEMA = {
    "type": "object",
    "properties": {"justificacion": {"type": "string"}, "puntaje": {"type": "integer", "minimum": 0, "maximum": 10}},
    "required": ["justificacion", "puntaje"],
}
PROMPT_JUEZ_JUSTIFICADO = """Eres un juez de relevancia. Pregunta: {pregunta}
Trozo:
\"\"\"{texto}\"\"\"
Explica en una frase corta si el trozo ayuda a responder y termina con "Puntaje: N" (N entero de 0 a 10)."""


def llamar(prompt: str, formato=None, temperatura: float = 0.0) -> str:
    from comun.llm import cliente_ollama

    extra = {"format": formato} if formato is not None else {}
    r = cliente_ollama.chat(model=MODELO_LLM, messages=[{"role": "user", "content": prompt}],
                            options={"temperature": temperatura, "num_predict": 150}, **extra)
    return r.message.content


def leer_texto_libre(respuesta: str):
    """Regex estricta: busca 'Puntaje: N'. Devuelve (puntaje o None, ¿hizo falta rescatarlo?)."""
    m = re.search(r"puntaje\W*(\d+)", respuesta, flags=re.IGNORECASE)
    if m and 0 <= int(m.group(1)) <= 10:
        return int(m.group(1))
    return None


def leer_json(respuesta: str):
    """Devuelve el entero de la clave 'puntaje' si existe y es un entero de 0 a 10; si no, None."""
    try:
        valor = json.loads(respuesta).get("puntaje")
    except (json.JSONDecodeError, AttributeError):
        return None
    return valor if isinstance(valor, int) and 0 <= valor <= 10 else None


if HAY_LLM:
    pares = [(q["pregunta"], t["texto"]) for q in dentro[:10] for t in buscar(q["pregunta"], k=5, coleccion=COLECCION)]
    fallos = {"texto libre + regex": 0, "esquema JSON": 0}
    ejemplos_fallo = []
    puntajes_libre, puntajes_esquema, respuestas_libres = [], [], []
    for pregunta, texto in pares:
        prompt = PROMPT_JUEZ_JUSTIFICADO.format(pregunta=pregunta, texto=texto)
        r_libre = llamar(prompt)
        r_esq = llamar(prompt, formato=ESQUEMA)
        p_libre, p_esq = leer_texto_libre(r_libre), leer_json(r_esq)
        fallos["texto libre + regex"] += p_libre is None
        fallos["esquema JSON"] += p_esq is None
        if p_libre is None and len(ejemplos_fallo) < 3:
            ejemplos_fallo.append(r_libre)
        puntajes_libre.append(p_libre)
        respuestas_libres.append(r_libre)
        puntajes_esquema.append(p_esq)
    print(f"Pares evaluados: {len(pares)}")
    for nombre, n in fallos.items():
        print(f"   {nombre:<22} fallos de interpretación: {n:>2}/{len(pares)} ({n / len(pares):.0%})")
    for e in ejemplos_fallo:
        print("   ejemplo de respuesta libre que la regex no entendió:", repr(e[:120]))
    equivocadas = 0
    for r in respuestas_libres:
        m = re.search(r"\d+", r)  # regex ingenua: el PRIMER número que aparezca
        if m and leer_texto_libre(r) is not None and int(m.group()) != leer_texto_libre(r):
            equivocadas += 1
    print(f"\nCon la regex ingenua r'\\d+' se leería un número equivocado en {equivocadas}/{len(pares)} respuestas"
          " (pesca cifras de la justificación, como '3.900' o '2', en vez del puntaje).")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# Ahora `format="json"` a secas, con el mismo prompt: el JSON siempre es válido, pero **las claves las
# inventa el modelo**.

# %%
if HAY_LLM:
    claves_vistas = {}
    for pregunta, texto in pares[:10]:
        r = llamar(PROMPT_JUEZ_JUSTIFICADO.format(pregunta=pregunta, texto=texto), formato="json")
        datos = json.loads(r)
        clave = tuple(sorted(datos)) if isinstance(datos, dict) else ("(no es un objeto)",)
        claves_vistas[clave] = claves_vistas.get(clave, 0) + 1
    print("Claves que devolvió format='json' en 10 pares:")
    for clave, n in claves_vistas.items():
        print(f"   {n} × {list(clave)}")
    print("¿Cuántas traen 'puntaje' como entero? Con el esquema, el 100 % por construcción.")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# Y la **varianza**: con temperatura 0.8 (más azar), repetimos 3 veces el juicio de 8 pares con cada
# método y medimos cuánto se mueve la nota de un mismo par (desviación estándar). Una nota que baila
# mucho para la misma entrada es un instrumento poco fiable.

# %%
import statistics

if HAY_LLM:
    for nombre, formato, lector in [("texto libre + regex", None, leer_texto_libre), ("esquema JSON", ESQUEMA, leer_json)]:
        desvios, perdidas = [], 0
        for pregunta, texto in pares[:40:5]:
            notas = [lector(llamar(PROMPT_JUEZ_JUSTIFICADO.format(pregunta=pregunta, texto=texto), formato, 0.8)) for _ in range(3)]
            validas = [n for n in notas if n is not None]
            perdidas += 3 - len(validas)
            if len(validas) >= 2:
                desvios.append(statistics.stdev(validas))
        print(f"{nombre:<22} desviación media de la nota de un mismo par: {statistics.mean(desvios):.2f} · notas ilegibles: {perdidas}/24")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# Qué te llevas de la Parte 4 (en esta máquina salió: texto libre 5/50 fallos, esquema 0/50; regex
# ingenua equivocada en 18/50; tus cifras pueden variar):
# - Con `gemma3:4b` y un prompt claro, el texto libre obedece el formato "Puntaje: N" **casi** siempre:
#   a veces escribe "Puntaje: N3", a veces la justificación se alarga y el puntaje no llega a escribirse.
#   Y con una regex ingenua (`\d+`) lees números equivocados sin darte cuenta, sin ningún error.
# - `format="json"` solo arregla la sintaxis: el modelo eligió claves como "puntuación" o "respuesta",
#   valores como `"10"` (texto, no número) y hasta objetos vacíos. Tu código igual fallaría.
# - El **esquema** fija claves y tipos: cero fallos de interpretación por construcción.
# - Pero el esquema **no** hace al juez más consistente: aquí la nota de un mismo par bailó incluso más con
#   esquema (≈ 0.7 contra ≈ 0.3 puntos con temperatura 0.8). Formato y consistencia son problemas distintos:
#   la consistencia se trabaja con temperatura 0, rúbricas claras y promediando varias corridas.
# - Regla práctica: **si un programa va a leer la salida del LLM, pide un esquema.**

# %% [markdown]
# ## 🔎 Profundizar (opcional): MMR, que los trozos no digan todos lo mismo
#
# Puedes saltarte esta parte. El top-k de la búsqueda trae los trozos **más parecidos a la pregunta**...
# que a veces se parecen mucho **entre sí** (dos trozos solapados que repiten el mismo párrafo). El LLM
# lee lo mismo dos veces y se pierde información distinta que también servía.
#
# **MMR** (*Maximal Marginal Relevance*, Carbonell y Goldstein, 1998) elige los trozos uno a uno con:
#
# ```
# siguiente = argmax  λ · sim(pregunta, d)  −  (1 − λ) · max sim(d, ya_elegido)
#              d             relevancia                  redundancia
#
# λ = 1   → solo relevancia (el top-k de siempre)
# λ = 0.5 → equilibrio
# λ → 0   → solo diversidad (aunque lo elegido se aleje de la pregunta)
# ```
#
# Lo implementamos a mano sobre 20 candidatos de una pregunta amplia y contamos, para 5 trozos elegidos,
# cuántos **documentos** y **secciones** distintos aparecen y la **redundancia** (coseno medio entre los
# elegidos: más bajo = más variado).

# %%
import itertools

import numpy as np

from comun.base_vectorial import cliente_qdrant
from comun import embed

pregunta_amplia = "Tengo alergias y no tomo leche de vaca, ¿qué puedo pedir?"
puntos = cliente_qdrant().query_points(COLECCION, query=embed(pregunta_amplia)[0].tolist(), limit=20,
                                       with_payload=True, with_vectors=True).points
V = np.array([p.vector for p in puntos])  # 20 × 1024, de norma 1
sim_q = np.array([p.score for p in puntos])  # coseno con la pregunta
sim_dd = V @ V.T  # coseno entre candidatos


def mmr(lambda_: float, k: int = 5) -> list[int]:
    elegidos = [int(np.argmax(sim_q))]
    while len(elegidos) < k:
        restantes = [i for i in range(len(puntos)) if i not in elegidos]
        valor = [lambda_ * sim_q[i] - (1 - lambda_) * max(sim_dd[i, j] for j in elegidos) for i in restantes]
        elegidos.append(restantes[int(np.argmax(valor))])
    return elegidos


print(f"Pregunta: {pregunta_amplia!r}\n")
print(f"{'λ':>4}{'documentos':>12}{'secciones':>11}{'redundancia':>13}{'relevancia media':>18}")
for lambda_ in [1.0, 0.7, 0.5, 0.3]:
    sel = mmr(lambda_)
    docs = {puntos[i].payload["fuente"] for i in sel}
    secciones = {puntos[i].payload["seccion"] for i in sel}
    redundancia = np.mean([sim_dd[a, b] for a, b in itertools.combinations(sel, 2)])
    print(f"{lambda_:>4}{len(docs):>12}{len(secciones):>11}{redundancia:>13.3f}{sim_q[sel].mean():>18.3f}")
    if lambda_ in (1.0, 0.3):
        print("      " + " | ".join(f"{puntos[i].payload['fuente'][:12]}›{puntos[i].payload['seccion'][:18]}" for i in sel))

# %% [markdown]
# Al bajar λ, la redundancia baja y aparecen más secciones/documentos, pero la relevancia media también
# baja: entran trozos menos parecidos a la pregunta. MMR sirve cuando el top-k viene lleno de casi-copias
# (trozos solapados, documentos duplicados) o cuando la pregunta es amplia y conviene cubrir varios temas.
# Con preguntas puntuales ("¿cuánto cuesta el Café Aurora?") el top-k normal suele ser lo mejor.
# Qdrant también trae MMR incorporado en la Query API: `query=NearestQuery(nearest=vector, mmr=Mmr(diversity=0.5))`
# (ahí `diversity` = 1 − λ).

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Agrega a `preguntas_fuera` tres preguntas tuyas "tramposas" (por ejemplo, "¿Cuánto cuesta un pasaje a Quilpué?"). ¿Dónde caen sus scores?
# 2. Cambia `k=8` por `k=4` en el reranking. ¿Sigue encontrando el trozo correcto? ¿Qué ganas y qué pierdes?
# 3. Modifica el `PROMPT_JUEZ` para que puntúe de 1 a 5. ¿Hay más empates? ¿Cambia el orden?
# 4. Mide cuánto tarda `reranquear` con `time.perf_counter()` y compáralo con lo que tarda `buscar`.
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué un umbral muy alto es tan malo como uno muy bajo?
# 2. ¿Por qué el reranker se aplica a 8 candidatos y no a toda la colección?
# 3. ¿En qué se diferencia un cross-encoder de la búsqueda con embeddings?
#
# <details><summary>Respuestas</summary>
#
# 1. Muy alto: rechaza preguntas válidas (el usuario recibe "no lo sé" cuando sí había respuesta).
#    Muy bajo: deja pasar preguntas de fuera y el LLM puede inventar. Se elige mirando ambos errores.
# 2. Porque es lento (una llamada por trozo). La búsqueda rápida reduce miles de trozos a unos pocos
#    candidatos y el reranker solo ordena esos.
# 3. Con embeddings, pregunta y trozo se convierten en vectores por separado y se comparan. Un
#    cross-encoder lee la pregunta y el trozo juntos y da un puntaje de relevancia directo: más preciso,
#    pero hay que ejecutarlo para cada par.
#
# </details>
