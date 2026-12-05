# %% [markdown]
# # Lección 1 · Medir la búsqueda: hit@k, recall, precision y MRR
#
# **Objetivo:** dejar de evaluar tu RAG "a ojo". Vas a medir con números qué tan bien encuentra
# la búsqueda vectorial los trozos correctos, usando el conjunto de evaluación `datos/evaluacion.json`.
#
# **Tiempo estimado:** 60 minutos.
#
# **Necesitas encendido:** Ollama (con `bge-m3`) y Qdrant (`docker compose up -d`).
#
# Plan de la lección:
# 1. Conocer el conjunto de evaluación.
# 2. Indexar los documentos en una colección propia de este nivel (`n5_c600`).
# 3. Escribir a mano las métricas: hit@k, recall@k, precision@k y rango recíproco.
# 4. Medir las 19 preguntas dentro de dominio y ver cómo cambian las métricas con k.

# %%
import json
import sys

import matplotlib.pyplot as plt

from comun import cargar_documentos, modelos_instalados, trocear_documentos
from comun.config import ARCHIVO_EVALUACION, DIR_SALIDAS, MODELO_EMBEDDINGS


def comprobar_servicios():
    """Comprueba Ollama (con el modelo de embeddings) y Qdrant. Si falta algo, explica cómo arreglarlo."""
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
    print("✅ Ollama y Qdrant están listos.")


comprobar_servicios()

# %% [markdown]
# ## 1. El conjunto de evaluación
#
# Son 20 preguntas con su respuesta conocida. Para cada una sabemos:
# - `fuente`: el archivo donde está la respuesta.
# - `debe_contener`: un fragmento **literal** que aparece en el trozo correcto.
#
# Con esas dos pistas podemos decidir automáticamente si un trozo recuperado es **relevante**.

# %%
evaluacion = json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
dentro = [q for q in evaluacion if not q.get("fuera_de_dominio")]
fuera = [q for q in evaluacion if q.get("fuera_de_dominio")]

print(f"Preguntas en total: {len(evaluacion)}  ·  dentro de dominio: {len(dentro)}  ·  fuera de dominio: {len(fuera)}")
print("\nTres ejemplos:")
for q in evaluacion[:2] + [evaluacion[3]]:
    print(f"  {q['id']}: {q['pregunta']}")
    print(f"       fuente = {q['fuente']}  ·  debe contener = '{q['debe_contener']}'")
print(f"\nLa pregunta fuera de dominio es: {fuera[0]['pregunta']!r} (no tiene trozo correcto)")

# %% [markdown]
# ## 2. Indexar en una colección propia del nivel
#
# Usamos lo que construiste en el nivel 4 (ahora en `comun`): trocear los 6 documentos con trozos de
# ~600 caracteres y 100 de solapamiento, y guardarlos en Qdrant en la colección `n5_c600`.
# Tarda unos segundos.

# %%
from comun.base_vectorial import buscar, indexar

COLECCION = "n5_c600"
trozos = trocear_documentos(cargar_documentos(), tamano=600, solapamiento=100)
indexar(trozos, coleccion=COLECCION, recrear=True)
print(f"Indexados {len(trozos)} trozos en la colección '{COLECCION}'.")

# %% [markdown]
# ## 3. ¿Cuándo un trozo es relevante?
#
# Regla de este curso: un trozo es relevante para una pregunta si viene de la **misma fuente** y
# **contiene** el fragmento `debe_contener`. Probemos con la pregunta del código E-47.

# %%
def es_relevante(trozo: dict, item: dict) -> bool:
    """True si el trozo responde la pregunta `item` del conjunto de evaluación."""
    if item.get("fuera_de_dominio"):
        return False
    return trozo["fuente"] == item["fuente"] and item["debe_contener"] in trozo["texto"]


pregunta_e04 = next(q for q in evaluacion if q["id"] == "e04")
resultados = buscar(pregunta_e04["pregunta"], k=4, coleccion=COLECCION)
print("Pregunta:", pregunta_e04["pregunta"])
for posicion, t in enumerate(resultados, start=1):
    marca = "✔ relevante" if es_relevante(t, pregunta_e04) else "✘"
    print(f"  {posicion}. score={t['score']:.3f}  {t['fuente']} › {t['seccion']}  {marca}")

# %% [markdown]
# ## 4. Las métricas, escritas a mano
#
# Para una pregunta tenemos un **ranking** (lista de ids de trozos, en orden) y el **conjunto** de ids
# relevantes. A veces hay más de un trozo relevante (por el solapamiento, el mismo fragmento puede quedar
# en dos trozos vecinos), por eso hablamos de *conjunto*.
#
# | Métrica | Fórmula para una pregunta |
# |---|---|
# | hit@k | 1 si algún id de los k primeros es relevante, si no 0 |
# | recall@k | relevantes encontrados en los k primeros / total de relevantes |
# | precision@k | relevantes encontrados en los k primeros / k |
# | rango recíproco (RR) | 1 / posición del primer relevante (0 si no está) |
#
# Promediando sobre todas las preguntas obtenemos **hit rate@k**, **recall@k**, **precision@k** y **MRR**.

# %%
def hit_at_k(ranking: list[str], relevantes: set[str], k: int) -> int:
    return int(any(id_ in relevantes for id_ in ranking[:k]))


def recall_at_k(ranking: list[str], relevantes: set[str], k: int) -> float:
    encontrados = {id_ for id_ in ranking[:k] if id_ in relevantes}
    return len(encontrados) / len(relevantes)


def precision_at_k(ranking: list[str], relevantes: set[str], k: int) -> float:
    return sum(id_ in relevantes for id_ in ranking[:k]) / k


def rango_reciproco(ranking: list[str], relevantes: set[str]) -> float:
    for posicion, id_ in enumerate(ranking, start=1):
        if id_ in relevantes:
            return 1 / posicion
    return 0.0


# Prueba con el ejemplo de la teoría: el relevante está en la posición 2 de 4
ejemplo_ranking = ["t7", "t2", "t9", "t4"]
ejemplo_relevantes = {"t2"}
print("Ejemplo de la teoría (relevante en la posición 2):")
print("  hit@4       =", hit_at_k(ejemplo_ranking, ejemplo_relevantes, 4))
print("  recall@4    =", recall_at_k(ejemplo_ranking, ejemplo_relevantes, 4))
print("  precision@4 =", precision_at_k(ejemplo_ranking, ejemplo_relevantes, 4))
print("  RR          =", rango_reciproco(ejemplo_ranking, ejemplo_relevantes))

# %% [markdown]
# ## 5. Medir las 19 preguntas dentro de dominio
#
# Truco de eficiencia: pedimos **10** resultados por pregunta una sola vez. Con esa lista podemos calcular
# las métricas para k = 1, 2, 3... 10 sin volver a buscar (los k primeros de una búsqueda con k=10 son
# los mismos que daría una búsqueda con k más chico).
#
# Para el recall necesitamos saber **todos** los trozos relevantes de cada pregunta: los sacamos de la
# lista completa de trozos que indexamos.

# %%
rankings, relevantes_por_pregunta = [], []
print(f"{'id':<5}{'pos. 1er relevante':>20}{'score top-1':>13}   pregunta")
for q in dentro:
    relevantes = {t["id"] for t in trozos if es_relevante(t, q)}
    resultados = buscar(q["pregunta"], k=10, coleccion=COLECCION)
    ranking = [t["id"] for t in resultados]
    rankings.append(ranking)
    relevantes_por_pregunta.append(relevantes)
    posicion = next((i for i, id_ in enumerate(ranking, start=1) if id_ in relevantes), None)
    texto_pos = str(posicion) if posicion else "no está"
    print(f"{q['id']:<5}{texto_pos:>20}{resultados[0]['score']:>13.3f}   {q['pregunta']}")

# %%
def promedio(valores) -> float:
    valores = list(valores)
    return sum(valores) / len(valores)


ks = [1, 2, 3, 4, 5, 10]
tabla = {}
pares = list(zip(rankings, relevantes_por_pregunta))
for k in ks:
    tabla[k] = {
        "hit": promedio(hit_at_k(r, rel, k) for r, rel in pares),
        "recall": promedio(recall_at_k(r, rel, k) for r, rel in pares),
        "precision": promedio(precision_at_k(r, rel, k) for r, rel in pares),
    }
mrr = promedio(rango_reciproco(r, rel) for r, rel in pares)

print(f"{'k':>3} {'hit rate@k':>11} {'recall@k':>9} {'precision@k':>12}")
for k in ks:
    print(f"{k:>3} {tabla[k]['hit']:>11.2f} {tabla[k]['recall']:>9.2f} {tabla[k]['precision']:>12.2f}")
print(f"\nMRR (búsqueda vectorial, chunk 600) = {mrr:.3f}")
print("Interpretación: un MRR cercano a 1 significa que el trozo correcto casi siempre sale en la posición 1.")

# %% [markdown]
# Fíjate en el **compromiso**: al subir k, el hit rate y el recall suben (o se quedan igual), pero la
# precision baja, porque metes más trozos que no sirven. Esos trozos de más ocupan espacio en el prompt
# y pueden distraer al LLM. Elegir k es elegir un equilibrio.

# %%
DIR_SALIDAS.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ks, [tabla[k]["hit"] for k in ks], marker="o", label="hit rate@k")
ax.plot(ks, [tabla[k]["recall"] for k in ks], marker="s", label="recall@k")
ax.plot(ks, [tabla[k]["precision"] for k in ks], marker="^", label="precision@k")
ax.set_xlabel("k (trozos recuperados)")
ax.set_ylabel("valor (0 a 1)")
ax.set_ylim(0, 1.05)
ax.set_title("Búsqueda vectorial en Nébula Café (chunk 600)")
ax.legend()
ax.grid(alpha=0.3)
ruta = DIR_SALIDAS / "n5_metricas_vs_k.png"
fig.savefig(ruta, dpi=120, bbox_inches="tight")
plt.show()
print("Gráfico guardado en", ruta)

# %% [markdown]
# ## 6. Mirar los casos que no salen primeros
#
# Las métricas te dicen **cuánto** falla; mirar los casos te dice **por qué**. Veamos qué trozo quedó
# en la posición 1 cuando el relevante no era el primero.

# %%
for q, ranking, relevantes in zip(dentro, rankings, relevantes_por_pregunta):
    if ranking[0] in relevantes:
        continue
    primero = next(t for t in trozos if t["id"] == ranking[0])
    print(f"{q['id']} · {q['pregunta']}")
    print(f"   quedó primero: {primero['fuente']} › {primero['seccion']}")
    print(f"   texto: {primero['texto'][:140]!r}...\n")

# %% [markdown]
# ### 6b. Ponerle nombre a cada fallo
#
# Con `bge-m3` casi no hay fallos en las 19 preguntas, así que añadimos un pequeño **set de estrés**: 10
# consultas difíciles como las que escribe la gente de verdad. A cada caso que no sale primero le ponemos
# **una etiqueta** que describe la causa. Las etiquetas las puse yo **a mano, después de leer el trozo que
# quedó primero** (así se hace en la práctica: mirar, diagnosticar, anotar):
#
# | etiqueta | qué pasa | ejemplo |
# |---|---|---|
# | código o nombre exacto | la clave es una palabra rara que el embedding "difumina" | `NB-2207`, "Eclipse" |
# | número | la pregunta gira en torno a una cifra | "¿Qué vale $1.900?" |
# | sinónimo | la pregunta usa otras palabras que el documento | "brebaje" ↔ "bebida" |
# | trozo partido | la respuesta está repartida en **dos** trozos | latte ($3.000) + avena ($400) |
# | pregunta ambigua | falta información para saber qué se busca | "¿Cuál es el horario?" |
# | dato ausente | la respuesta **no está** en los documentos | "¿Tienen estacionamiento?" |

# %%
from collections import Counter

estres = [
    {"id": "s01", "pregunta": "NB-2207", "fuente": "maquina_vesta_3000.md", "debe_contener": "NB-2207"},
    {"id": "s02", "pregunta": "E-34", "fuente": "maquina_vesta_3000.md", "debe_contener": "Presión de bomba"},
    {"id": "s03", "pregunta": "¿Qué bebida cuesta $3.600?", "fuente": "menu.md", "debe_contener": "$3.600"},
    {"id": "s04", "pregunta": "¿Qué vale $1.900?", "fuente": "menu.md", "debe_contener": "$1.900"},
    {"id": "s05", "pregunta": "cuanto cobran por el brebaje con cardamomo", "fuente": "menu.md", "debe_contener": "$3.900"},
    {"id": "s06", "pregunta": "¿Cuánto cuesta un latte con leche de avena?", "fuente": "menu.md", "debe_contener": "Latte | $3.000"},
    {"id": "s07", "pregunta": "¿Cuál es el horario?", "fuente": "maquina_vesta_3000.md", "debe_contener": "8:00 a 20:00"},
    {"id": "s08", "pregunta": "¿Cuánto cuesta?", "fuente": "menu.md", "debe_contener": "$3.900"},
    {"id": "s09", "pregunta": "¿Tienen estacionamiento para autos?", "fuente": None, "debe_contener": None},
    {"id": "s10", "pregunta": "¿Cuánto cuesta el café en grano para llevar?", "fuente": None, "debe_contener": None},
]
ETIQUETAS = {  # diagnóstico hecho a mano, leyendo el trozo que quedó primero en cada caso
    "e02": "código o nombre exacto", "s01": "código o nombre exacto", "s02": "código o nombre exacto",
    "s03": "número", "s04": "número", "s05": "sinónimo", "s06": "trozo partido",
    "s07": "pregunta ambigua", "s08": "pregunta ambigua", "s09": "dato ausente", "s10": "dato ausente",
}
TECNICA = {  # qué conviene PROBAR (y medir) para cada tipo de fallo
    "código o nombre exacto": "búsqueda híbrida con BM25 (lección 2)",
    "número": "híbrida con BM25 + comprobar cifras en la respuesta (lecciones 2 y 5)",
    "sinónimo": "reescritura / multi-query / HyDE (lección 4) o un modelo de embeddings mejor (lección 7)",
    "trozo partido": "trozos más grandes, más solapamiento o subir k (lección 6)",
    "pregunta ambigua": "reescritura con el historial de la conversación o pedir una aclaración (lección 4)",
    "dato ausente": "umbral de score y responder 'no lo sé' (lección 3); buscar mejor no lo arregla",
}


def fuente_ok(t, item):
    return item["fuente"] is not None and es_relevante(t, item)


fallos_etiquetados = []
for item in dentro + estres:
    resultados = buscar(item["pregunta"], k=4, coleccion=COLECCION)
    pos = next((i for i, t in enumerate(resultados, start=1) if fuente_ok(t, item)), None)
    if pos == 1:
        continue
    etiqueta = ETIQUETAS.get(item["id"], "sin etiquetar (¡revísala tú!)")
    fallos_etiquetados.append(etiqueta)
    print(f"{item['id']:<4} pos. {str(pos or '✘'):<3} [{etiqueta}]  {item['pregunta']!r}  → quedó 1.º: {resultados[0]['seccion']}")

print("\nFrecuencia de cada tipo de fallo (k=4, fallo = el relevante no salió 1.º):")
for etiqueta, n in Counter(fallos_etiquetados).most_common():
    print(f"   {n} × {etiqueta:<24} → probar: {TECNICA.get(etiqueta, 'diagnosticar primero')}")

# %% [markdown]
# Esta tabla de frecuencias es tu **plan de trabajo**: ataca primero la etiqueta más frecuente. Y fíjate en
# que **no todos los fallos se arreglan buscando mejor**: el "dato ausente" se arregla enseñando al sistema
# a decir "no lo sé", y la "pregunta ambigua", pidiendo más información. Si no etiquetas, corres el riesgo de
# probar la técnica de moda contra un fallo que no la necesita.

# %% [markdown]
# ## 7. ¿Y la pregunta fuera de dominio?
#
# La búsqueda **siempre** devuelve k trozos, aunque no tengan nada que ver. Mira los scores: son más bajos
# que los de las preguntas de verdad. En la lección 3 usaremos eso para decir "no lo sé".

# %%
resultados_fuera = buscar(fuera[0]["pregunta"], k=3, coleccion=COLECCION)
print("Pregunta fuera de dominio:", fuera[0]["pregunta"])
for t in resultados_fuera:
    print(f"   score={t['score']:.3f}  {t['fuente']} › {t['seccion']}")
scores_top1 = [buscar(q["pregunta"], k=1, coleccion=COLECCION)[0]["score"] for q in dentro]
print(f"\nScore top-1 más bajo entre las preguntas de verdad: {min(scores_top1):.3f}")
print(f"Score top-1 de la pregunta fuera de dominio:        {resultados_fuera[0]['score']:.3f}")

# %% [markdown]
# ## 🔎 Profundizar (opcional): nDCG, cuando "relevante" no es sí o no
#
# Puedes saltarte esta parte. Hit y MRR tratan cada trozo como relevante (1) o no (0). Pero en la vida
# real hay grados: un trozo trae **la respuesta completa** (2), otro solo **ayuda un poco** (1) y otro
# **no sirve** (0). La métrica que aprovecha esos grados es **nDCG** (*normalized Discounted Cumulative
# Gain*, de Järvelin y Kekäläinen, 2002, pensada para buscadores web):
#
# ```
# DCG@k  = Σ  relevancia(i) / log2(i + 1)        (i = posición, desde 1)
#          → cada posición "descuenta": la 1 divide por log2(2)=1, la 2 por 1.58, la 5 por 2.58
# IDCG@k = el DCG del ranking IDEAL (los mismos trozos ordenados de mayor a menor relevancia)
# nDCG@k = DCG@k / IDCG@k                        (entre 0 y 1; 1 = orden perfecto)
# ```
#
# **Ejemplo a mano.** Dos rankings de 5 trozos con relevancia graduada:
#
# ```
# A = [1, 2, 0, 0, 0]   (algo útil arriba, la respuesta completa en la 2.ª)
# B = [1, 0, 0, 0, 2]   (algo útil arriba, la respuesta completa en la 5.ª)
#
# Si "relevante" = relevancia ≥ 1: los dos tienen hit@5 = 1 y RR = 1/1 = 1  → hit y MRR NO los distinguen
#
# DCG(A) = 1/log2(2) + 2/log2(3) = 1 + 2/1.585 = 1 + 1.262 = 2.262
# DCG(B) = 1/log2(2) + 2/log2(6) = 1 + 2/2.585 = 1 + 0.774 = 1.774
# ideal  = [2, 1, 0, 0, 0] → IDCG = 2/1 + 1/1.585 = 2.631
# nDCG(A) = 2.262 / 2.631 = 0.860       nDCG(B) = 1.774 / 2.631 = 0.674
# ```

# %%
import math


def dcg(relevancias: list[int], k: int) -> float:
    return sum(rel / math.log2(i + 1) for i, rel in enumerate(relevancias[:k], start=1))


def ndcg(relevancias: list[int], k: int) -> float:
    ideal = dcg(sorted(relevancias, reverse=True), k)
    return dcg(relevancias, k) / ideal if ideal else 0.0


A, B = [1, 2, 0, 0, 0], [1, 0, 0, 0, 2]
for nombre, r in [("A", A), ("B", B)]:
    ids = [f"t{i}" for i in range(len(r))]                   # ids inventados para reutilizar las métricas
    relevantes = {id_ for id_, x in zip(ids, r) if x >= 1}   # "relevante" en versión sí/no
    print(f"{nombre} = {r}  hit@5 = {hit_at_k(ids, relevantes, 5)}  RR = {rango_reciproco(ids, relevantes):.2f}"
          f"  nDCG@5 = {ndcg(r, 5):.3f}")

try:  # comprobación con una librería conocida (scikit-learn usa la misma fórmula)
    from sklearn.metrics import ndcg_score

    print("scikit-learn confirma:", [round(float(ndcg_score([r], [[5, 4, 3, 2, 1]], k=5)), 3) for r in (A, B)])
except ImportError:
    pass

# %% [markdown]
# Y con un ranking real: para "¿Cuántos días libres al año me corresponden por vacaciones?" ponemos
# relevancia 2 al trozo que contiene "15 días hábiles", 1 a los trozos del mismo documento
# (`politicas_empleados.md`, ayudan a dar contexto) y 0 al resto. Ojo con un detalle importante: el
# ranking ideal se calcula con **todos** los trozos de la colección (los útiles que el buscador NO trajo
# también cuentan); si no, cualquier ranking con un solo relevante arriba sacaría nDCG = 1.

# %%
def grado(t: dict, item: dict) -> int:
    return 2 if es_relevante(t, item) else 1 if t["fuente"] == item["fuente"] else 0


q_vac = next(q for q in dentro if q["id"] == "e05")
ranking_vac = buscar(q_vac["pregunta"], k=5, coleccion=COLECCION)
grados = [grado(t, q_vac) for t in ranking_vac]
for pos, (t, g) in enumerate(zip(ranking_vac, grados), start=1):
    print(f"   {pos}. relevancia {g}  {t['fuente']} › {t['seccion']}")
# El ranking ideal se arma con TODOS los trozos de la colección, no solo con los 5 recuperados
ideal_coleccion = sorted((grado(t, q_vac) for t in trozos), reverse=True)
ndcg_real = dcg(grados, 5) / dcg(ideal_coleccion, 5)
print(f"Ideal (los 5 mejores grados de toda la colección): {ideal_coleccion[:5]}")
print(f"hit@5 = 1 y RR = 1, pero nDCG@5 = {ndcg_real:.3f}: el buscador trajo el dato arriba y luego trozos que no ayudan.")

# %% [markdown]
# Cuándo usar nDCG: cuando tienes etiquetas graduadas (más trabajo de anotación) y te importa el orden de
# **todos** los trozos que van al LLM, no solo el primero. Para empezar, hit@k y MRR bastan.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Cambia `tamano=600` por `tamano=300` al trocear (y vuelve a indexar). ¿Cambia el MRR? ¿Y la cantidad de trozos?
# 2. Agrega a `ks` el valor `20`. ¿Qué le pasa a la precision?
# 3. Inventa una pregunta tuya con su `fuente` y `debe_contener` (por ejemplo sobre el "Kuchen de murta")
#    y añádela a `dentro` antes de medir. ¿La encuentra en la posición 1?
# 4. Cambia la regla de `es_relevante` para que solo mire la `fuente`. ¿Por qué las métricas suben? ¿Es más honesta o menos?
#
# ## ✅ Autoevaluación rápida
#
# 1. Si una pregunta tiene su relevante en la posición 3, ¿cuánto valen su hit@2, su hit@4 y su RR?
# 2. ¿Por qué el hit rate nunca baja al subir k, pero la precision sí puede bajar?
# 3. ¿Por qué no basta con mirar el hit rate y conviene mirar también el MRR?
#
# <details><summary>Respuestas</summary>
#
# 1. hit@2 = 0 (no está en los 2 primeros), hit@4 = 1, RR = 1/3 ≈ 0.33.
# 2. Al agregar trozos al final de la lista no puedes "perder" un relevante que ya estaba, así que el hit
#    se mantiene o sube. La precision divide por k: si los trozos nuevos no son relevantes, baja.
# 3. Dos sistemas pueden tener el mismo hit rate@4, pero uno pone el relevante en la posición 1 y el otro
#    en la 4. El MRR distingue esos casos, y el LLM aprovecha mejor la información que va arriba.
#
# </details>
