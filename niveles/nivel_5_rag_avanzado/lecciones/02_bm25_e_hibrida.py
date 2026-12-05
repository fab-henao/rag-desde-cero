# %% [markdown]
# # Lección 2 · BM25 y búsqueda híbrida con RRF
#
# **Objetivo:** entender la búsqueda por palabras clave (BM25), compararla pregunta por pregunta con la
# búsqueda vectorial y combinarlas con Reciprocal Rank Fusion (RRF) para hacer búsqueda híbrida.
#
# **Tiempo estimado:** 60 minutos.
#
# **Necesitas encendido:** Ollama (con `bge-m3`) y Qdrant.
#
# Plan:
# 1. Ver cómo BM25 "lee" un texto (tokens) y calcular a mano el IDF de algunas palabras.
# 2. Comparar vectorial, BM25 e híbrida en las 19 preguntas del conjunto de evaluación.
# 3. Programar RRF a mano y compararlo con el de `comun`.
# 4. Descubrir dónde BM25 sí marca la diferencia: códigos y nombres propios.

# %%
import json
import math
import sys

import matplotlib.pyplot as plt

from comun import cargar_documentos, modelos_instalados, tokenizar, trocear_documentos
from comun.config import ARCHIVO_EVALUACION, DIR_SALIDAS, MODELO_EMBEDDINGS


def comprobar_servicios():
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

from comun.base_vectorial import buscar, buscar_bm25, buscar_hibrido, fusion_rrf, indexar

COLECCION = "n5_c600"
trozos = trocear_documentos(cargar_documentos(), tamano=600, solapamiento=100)
indexar(trozos, coleccion=COLECCION, recrear=True)
evaluacion = json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
dentro = [q for q in evaluacion if not q.get("fuera_de_dominio")]
print(f"Colección '{COLECCION}' lista con {len(trozos)} trozos. Preguntas dentro de dominio: {len(dentro)}")

# %% [markdown]
# ## 1. Cómo ve BM25 un texto: tokens
#
# BM25 no entiende significado: compara **palabras**. Antes de comparar, `comun.tokenizar` pasa todo a
# minúsculas, quita tildes y separa en palabras. Ojo: mantiene juntos los códigos con guion (`E-47` → `e-47`).

# %%
for frase in ["La máquina muestra el código E-47", "Indica el código de cliente NB-2207", "¿Dónde está la contraseña de internet?"]:
    print(f"{frase!r:45} → {tokenizar(frase)}")

# %% [markdown]
# ## 2. IDF a mano: las palabras raras valen más
#
# IDF ≈ log(N / df), donde N es el total de trozos y df es en cuántos trozos aparece la palabra.
# (BM25 usa una variante un poco más elaborada, pero la intuición es exactamente esta.)

# %%
tokens_por_trozo = [set(tokenizar(t["texto"])) for t in trozos]
N = len(trozos)
print(f"Total de trozos N = {N}\n")
print(f"{'palabra':<12}{'df (trozos)':>12}{'IDF ≈ log(N/df)':>18}")
for palabra in ["de", "la", "cafe", "maquina", "e-47", "nb-2207", "caudalimetro"]:
    df = sum(palabra in tokens for tokens in tokens_por_trozo)
    idf = math.log(N / df) if df else float("inf")
    print(f"{palabra:<12}{df:>12}{idf:>18.2f}")
print("\nConclusión: 'de' casi no aporta (está en todas partes); 'e-47' o 'nb-2207' son un 'sombrero de astronauta'.")

# %% [markdown]
# ## 3. BM25 en acción: donde acierta y donde se pierde
#
# Usamos `comun.buscar_bm25` (internamente usa la librería `rank_bm25`).
# - "E-47": la palabra exacta está en el trozo → BM25 lo encuentra.
# - "contraseña de internet": el documento dice "clave" y "wifi" → **ninguna palabra importante en común**.

# %%
for consulta, pista in [("E-47", "caudalímetro"), ("¿Dónde encuentro la contraseña de internet?", "ticket")]:
    print(f"Consulta: {consulta!r}")
    for nombre, funcion in [("vectorial", buscar), ("BM25     ", buscar_bm25)]:
        res = funcion(consulta, k=3, coleccion=COLECCION)
        posicion = next((i for i, t in enumerate(res, start=1) if pista in t["texto"]), None)
        print(f"   {nombre}: trozo correcto en posición {posicion or 'no está en top 3'}  "
              f"(score top-1 = {res[0]['score']:.3f})")
    print()

# %% [markdown]
# ## 4. Comparación pregunta por pregunta
#
# Ahora la prueba de verdad: las 19 preguntas, con k=4, en las tres modalidades.
# `buscar_hibrido` pide 20 candidatos a cada buscador y los fusiona con RRF.

# %%
def es_relevante(trozo: dict, item: dict) -> bool:
    return trozo["fuente"] == item["fuente"] and item["debe_contener"] in trozo["texto"]


def posicion_relevante(resultados: list[dict], item: dict):
    return next((i for i, t in enumerate(resultados, start=1) if es_relevante(t, item)), None)


K = 4
modos = {"vectorial": buscar, "bm25": buscar_bm25, "hibrida": buscar_hibrido}
posiciones = {modo: [] for modo in modos}
print(f"{'id':<5}{'vectorial':>10}{'bm25':>7}{'híbrida':>9}   pregunta")
for q in dentro:
    fila = []
    for modo, funcion in modos.items():
        pos = posicion_relevante(funcion(q["pregunta"], k=K, coleccion=COLECCION), q)
        posiciones[modo].append(pos)
        fila.append(str(pos) if pos else "✘")
    print(f"{q['id']:<5}{fila[0]:>10}{fila[1]:>7}{fila[2]:>9}   {q['pregunta']}")

resumen = {}
for modo, lista in posiciones.items():
    hit = sum(p is not None for p in lista) / len(lista)
    mrr = sum(1 / p for p in lista if p) / len(lista)
    resumen[modo] = (hit, mrr)
print(f"\n{'modo':<10}{'hit rate@4':>12}{'MRR':>8}")
for modo, (hit, mrr) in resumen.items():
    print(f"{modo:<10}{hit:>12.2f}{mrr:>8.2f}")

# %% [markdown]
# **¡Sorpresa!** Con este corpus tan pequeño y un modelo tan bueno como `bge-m3`, la búsqueda vectorial
# sola ya es excelente, y BM25 falla en preguntas sin palabras en común con el documento:
# - "¿En qué fecha **nació la empresa**?" ↔ el documento dice "fue **fundada** el 14 de marzo de 2019".
# - "contraseña de internet" ↔ "clave del wifi".
# - "**gramos**" ↔ "18 **g**".
#
# Y la híbrida puede quedar **por debajo** de la vectorial: cuando BM25 trae ruido, RRF lo mezcla con lo bueno.
# Esta es la lección más importante del nivel: **ninguna técnica gana siempre; se mide**.

# %%
DIR_SALIDAS.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 4))
nombres = list(resumen)
x = range(len(nombres))
ax.bar([i - 0.2 for i in x], [resumen[n][0] for n in nombres], width=0.4, label="hit rate@4")
ax.bar([i + 0.2 for i in x], [resumen[n][1] for n in nombres], width=0.4, label="MRR")
ax.set_xticks(list(x), nombres)
ax.set_ylim(0, 1.1)
ax.set_title("Vectorial vs BM25 vs híbrida (chunk 600, k=4)")
ax.legend()
ruta = DIR_SALIDAS / "n5_vectorial_bm25_hibrida.png"
fig.savefig(ruta, dpi=120, bbox_inches="tight")
plt.show()
print("Gráfico guardado en", ruta)

# %% [markdown]
# ## 5. RRF escrito a mano
#
# Reciprocal Rank Fusion: puntaje(trozo) = Σ 1 / (constante + posición), sumando sobre cada lista donde
# aparece. Solo mira **posiciones**, por eso no importa que el coseno valga 0.6 y BM25 valga 7.
# Primero con el ejemplo de la teoría y luego con datos reales.

# %%
def mi_fusion_rrf(listas: list[list[str]], k: int = 4, constante: int = 60) -> list[tuple[str, float]]:
    puntos: dict[str, float] = {}
    for lista in listas:
        for posicion, id_ in enumerate(lista, start=1):
            puntos[id_] = puntos.get(id_, 0.0) + 1 / (constante + posicion)
    return sorted(puntos.items(), key=lambda par: (-par[1], par[0]))[:k]


vectorial_ej = ["T3", "T1", "T7", "T2"]
bm25_ej = ["T1", "T9", "T3", "T4"]
print("Ejemplo de la teoría:")
for id_, puntaje in mi_fusion_rrf([vectorial_ej, bm25_ej], k=6):
    print(f"   {id_}: {puntaje:.5f}")

# %%
pregunta = "¿Qué código de cliente doy al llamar al soporte técnico?"
lista_vec = buscar(pregunta, k=10, coleccion=COLECCION)
lista_bm25 = buscar_bm25(pregunta, k=10, coleccion=COLECCION)
mia = mi_fusion_rrf([[t["id"] for t in lista_vec], [t["id"] for t in lista_bm25]], k=4)
oficial = fusion_rrf([lista_vec, lista_bm25], k=4)
print("Pregunta:", pregunta)
print(f"{'pos':<4}{'mi RRF':<55}{'RRF de comun'}")
for i, ((id_mio, p_mio), t) in enumerate(zip(mia, oficial), start=1):
    print(f"{i:<4}{id_mio[:44]:<45}{p_mio:.4f}    {t['id'][:44]} ({t['score']:.4f})")
print("¿Coinciden los ids?", [i for i, _ in mia] == [t["id"] for t in oficial])

# %% [markdown]
# ## 6. Dónde BM25 sí marca la diferencia: códigos y nombres propios
#
# Busquemos **solo** un código o un nombre propio, como haría un técnico apurado. Compara el score
# vectorial con el de una pregunta fuera de dominio ("¿Cuál es la capital de Francia?").

# %%
consultas = [("NB-2207", "NB-2207"), ("E-34", "Presión de bomba"), ("Camila Soto", "Camila Soto"),
             ("Técnica Andes", "Técnica Andes"), ("¿Cuál es la capital de Francia?", None)]
print(f"{'consulta':<34}{'coseno top-1':>13}{'¿acierta?':>10}{'BM25 top-1':>12}{'¿acierta?':>10}")
for consulta, pista in consultas:
    v = buscar(consulta, k=1, coleccion=COLECCION)[0]
    b = buscar_bm25(consulta, k=1, coleccion=COLECCION)[0]
    acierta_v = "-" if pista is None else ("sí" if pista in v["texto"] else "NO")
    acierta_b = "-" if pista is None else ("sí" if pista in b["texto"] else "NO")
    print(f"{consulta:<34}{v['score']:>13.3f}{acierta_v:>10}{b['score']:>12.2f}{acierta_b:>10}")

bm25_francia = buscar_bm25("¿Cuál es la capital de Francia?", k=1, coleccion=COLECCION)[0]
print("\nTrozo que BM25 eligió para la pregunta de Francia:")
print("  ", bm25_francia["fuente"], "›", bm25_francia["seccion"], "→", repr(bm25_francia["texto"][:160]), "...")

# %% [markdown]
# Observa (tus números pueden variar un poco, pero el patrón se repite):
# - Con consultas de **una o dos palabras raras**, la búsqueda vectorial puede traer el trozo
#   **equivocado** y con un **coseno bajísimo**, parecido al de la pregunta sobre Francia. Para el modelo
#   de embeddings, "NB-2207" es "algo con letras y números", y "Camila Soto" es "un nombre de persona".
# - BM25 acierta esos casos con un puntaje claro, porque esos tokens son rarísimos (IDF alto).
# - Pero BM25 tampoco es mágico: para "capital de Francia" igual devuelve un trozo (uno corto que comparte
#   palabras como "es" o "la") y con un puntaje que puede ser **mayor** que el de un código bien encontrado.
#   Los puntajes BM25 no tienen una escala fija: no sirven para decidir "esto está fuera de dominio".
# - Moraleja: cada buscador falla de forma distinta, y por eso combinarlos (híbrida) los hace más robustos.
#   En un corpus con cientos de manuales y miles de códigos parecidos (E-34, E-43, E-47...), la híbrida
#   suele ganar con claridad.
#
# Esto ya está en `comun` (`buscar_bm25`, `fusion_rrf`, `buscar_hibrido`) y en el ejercicio 5.2 programarás tu propia RRF.

# %% [markdown]
# ---
# # 🔎 Profundizar (opcional)
#
# El camino principal de la lección termina aquí: puedes saltar directo a "🧪 Experimenta". Los cuatro
# bloques que siguen abren las cajas negras de esta lección:
#
# - **A.** La fórmula completa de BM25 (qué hacen `k1` y `b`) y un barrido de parámetros.
# - **B.** Fusión lineal `α·denso + (1−α)·BM25`, y por qué hay que normalizar.
# - **C.** Vectores **dispersos** en Qdrant (`n5_sparse`): BM25 guardado dentro de la base vectorial.
# - **D.** La híbrida hecha **por el servidor** con la Query API de Qdrant (RRF y DBSF).
#
# Para tener más preguntas usamos también las 20 reservadas del nivel (`datos/evaluacion_reservada.json`).

# %%
import time

from comun import embed
from comun.config import DIR_NIVELES

reservadas = json.loads((DIR_NIVELES / "nivel_5_rag_avanzado" / "datos" / "evaluacion_reservada.json").read_text(encoding="utf-8"))["preguntas"]
dataset = dentro + reservadas
print(f"Preguntas para los bloques de profundización: {len(dataset)}")

# %% [markdown]
# ## 🔎 A. La fórmula completa de BM25
#
# Para una consulta Q y un trozo D, BM25 suma una contribución por cada palabra q de la consulta:
#
# ```
#                         f(q,D) · (k1 + 1)
# BM25(D,Q) = Σ IDF(q) · ─────────────────────────────────────────
#             q∈Q        f(q,D) + k1 · (1 − b + b · |D| / largo_medio)
#
# f(q,D)       = cuántas veces aparece q en el trozo D (TF)
# |D|          = largo del trozo en palabras;  largo_medio = promedio de todos los trozos
# IDF(q)       = log( (N − df + 0.5) / (df + 0.5) )      ← versión de rank_bm25 (Okapi)
# k1 (≈1.2-2)  = SATURACIÓN del TF: con k1 pequeño, repetir la palabra casi no suma; con k1 grande,
#                cada repetición sigue sumando. Con k1 = 0, solo importa si la palabra está o no.
# b  (0 a 1)   = NORMALIZACIÓN POR LARGO: con b = 1 un trozo largo se castiga del todo (tiene más
#                palabras "por casualidad"); con b = 0 el largo no importa.
# ```
#
# De dónde sale: BM25 ("Best Matching 25", el intento n.º 25 de una familia de fórmulas) viene del
# modelo probabilístico de Robertson y Spärck Jones (años 70-90, sistema Okapi de la City University de
# Londres). Hoy es el ranking por defecto de Elasticsearch, OpenSearch y Lucene.
#
# Escribámosla a mano y comprobemos que da lo mismo que la librería `rank_bm25`.

# %%
from rank_bm25 import BM25Okapi

corpus_tokens = [tokenizar(t["texto"]) for t in trozos]


def bm25_a_mano(consulta: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
    N = len(corpus_tokens)
    largo_medio = sum(len(d) for d in corpus_tokens) / N
    df = {}
    for doc in corpus_tokens:
        for palabra in set(doc):
            df[palabra] = df.get(palabra, 0) + 1
    idf = {w: math.log((N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    piso = 0.25 * sum(idf.values()) / len(idf)  # rank_bm25 cambia los IDF negativos por este "piso"
    idf = {w: (v if v >= 0 else piso) for w, v in idf.items()}
    puntajes = []
    for doc in corpus_tokens:
        s = 0.0
        for q in tokenizar(consulta):
            f = doc.count(q)
            s += idf.get(q, 0.0) * f * (k1 + 1) / (f + k1 * (1 - b + b * len(doc) / largo_medio))
        puntajes.append(s)
    return puntajes


consulta = "La máquina muestra el código E-47"
mios = bm25_a_mano(consulta)
libreria = BM25Okapi(corpus_tokens).get_scores(tokenizar(consulta))
mejor = max(range(len(mios)), key=lambda i: mios[i])
correcto = next(i for i, t in enumerate(trozos) if "E-47" in t["texto"])
print(f"Consulta: {consulta!r}")
print(f"Trozo ganador:  {trozos[mejor]['seccion']:<18} · a mano {mios[mejor]:.4f} · rank_bm25 {libreria[mejor]:.4f}")
print(f"Trozo correcto: {trozos[correcto]['seccion']:<18} · a mano {mios[correcto]:.4f} · rank_bm25 {libreria[correcto]:.4f}")
print("¿Coinciden los 40 puntajes?", all(abs(a - b) < 1e-9 for a, b in zip(mios, libreria)))

# Desglose: cuánto aporta cada palabra de la consulta a cada uno de los dos trozos
print(f"\n{'palabra':<9}{'al ganador':>11}{'al correcto':>12}")
for q in dict.fromkeys(tokenizar(consulta)):
    aporte = bm25_a_mano(q)
    print(f"{q:<9}{aporte[mejor]:>11.3f}{aporte[correcto]:>12.3f}")

# %% [markdown]
# Ahora el barrido: k1 ∈ {0,5; 1,2; 2} × b ∈ {0; 0,75; 1}, midiendo hit@3 con las 39 preguntas.

# %%
def hit_bm25(bm25: BM25Okapi, tokenizador, k: int = 3) -> float:
    aciertos = 0
    for q in dataset:
        puntajes = bm25.get_scores(tokenizador(q["pregunta"]))
        orden = sorted(range(len(trozos)), key=lambda i: -puntajes[i])[:k]
        aciertos += any(es_relevante(trozos[i], q) for i in orden)
    return aciertos / len(dataset)


print(f"{'':>8}" + "".join(f"{'b=' + str(b):>9}" for b in [0, 0.75, 1]))
for k1 in [0.5, 1.2, 2.0]:
    fila = [hit_bm25(BM25Okapi(corpus_tokens, k1=k1, b=b), tokenizar) for b in [0, 0.75, 1]]
    print(f"k1={k1:<5}" + "".join(f"{h:>9.2f}" for h in fila))
print(f"(hit@3 de BM25 sobre {len(dataset)} preguntas; una pregunta = {1 / len(dataset):.3f})")

# %% [markdown]
# ¿Y si quitamos palabras vacías (*stopwords*: "de", "la", "que"...) y recortamos las palabras a su raíz
# (*stemming*: "descalcificar", "descalcifica" → "descalcific")? Escribimos ambas cosas a mano, en
# versión mínima, para que no sean una caja negra (en producción se usan listas y stemmers como Snowball).

# %%
STOPWORDS = set("""a al algo como con cual cuales cuando de del donde el ella en es esa ese esta este hay
la las le les lo los me mi mis muy no o para pero por que se si sin son su sus te tiene tu un una uno unos y ya""".split())
SUFIJOS = ["amientos", "imientos", "amiento", "imiento", "aciones", "uciones", "adoras", "adores", "ancias",
           "mente", "acion", "ucion", "adora", "ador", "ancia", "ables", "ibles", "able", "ible", "istas", "ista",
           "osos", "osas", "oso", "osa", "ando", "iendo", "ados", "idos", "adas", "idas", "ado", "ido", "ada", "ida",
           "ar", "er", "ir", "es", "as", "os", "a", "o", "e", "s"]


def raiz(palabra: str) -> str:
    if "-" in palabra or any(c.isdigit() for c in palabra):  # códigos y números se dejan intactos
        return palabra
    for suf in SUFIJOS:
        if palabra.endswith(suf) and len(palabra) - len(suf) >= 4:
            return palabra[: -len(suf)]
    return palabra


variantes = {
    "tal cual": tokenizar,
    "sin stopwords": lambda t: [w for w in tokenizar(t) if w not in STOPWORDS],
    "stemming": lambda t: [raiz(w) for w in tokenizar(t)],
    "sin stopwords + stemming": lambda t: [raiz(w) for w in tokenizar(t) if w not in STOPWORDS],
}
print("Ejemplo:", variantes["sin stopwords + stemming"]("¿Con cuánto tiempo de aviso tengo que pedir un cambio de turno?"))
for nombre, tok in variantes.items():
    bm25 = BM25Okapi([tok(t["texto"]) for t in trozos])
    print(f"   {nombre:<26} hit@3 = {hit_bm25(bm25, tok):.2f}")

# %% [markdown]
# Lo que conviene notar (tus cifras pueden variar algo):
# - En el desglose del E-47, la palabra "codigo" (aparece en pocos trozos, IDF alto) empujó al trozo de
#   **Servicio técnico** ("código de cliente") por encima del trozo correcto, donde sí está "e-47". BM25
#   premia palabras raras aunque se usen con otro sentido; no entiende nada, solo cuenta.
# - En el barrido, todas las combinaciones de k1 y b quedan a una pregunta de distancia: con este corpus,
#   los valores por defecto (k1 = 1.2-1.5, b = 0.75) están bien y no vale la pena ajustarlos.
# - `b` decide cuánto se castiga a los trozos largos. Con trozos de largo muy parecido (los nuestros
#   rondan los 600 caracteres) mover `b` cambia poco; en un corpus con fichas de 1 línea mezcladas con
#   manuales de 5 páginas, `b` es decisivo.
# - Quitar stopwords casi no cambia BM25: el IDF ya les daba un peso cercano a 0 (lo viste en el §2).
# - El stemming ayuda cuando la pregunta y el documento usan **formas distintas** de la misma palabra
#   ("descalcificar" ↔ "descalcifica"), pero un stemmer tosco también junta palabras que no tienen nada
#   que ver. Como siempre: se mide.

# %% [markdown]
# ## 🔎 B. Fusión lineal: α·denso + (1 − α)·BM25
#
# RRF mira solo posiciones. La alternativa clásica es **sumar puntajes con un peso α**:
#
# ```
# puntaje(trozo) = α · coseno_normalizado + (1 − α) · bm25_normalizado        (α entre 0 y 1)
#   α = 1 → solo vectorial        α = 0 → solo BM25
# ```
#
# **Hay que normalizar** porque las escalas no se parecen: el coseno vive entre ~0.3 y ~0.7 y BM25 puede
# valer 0 o 12. Sin normalizar, BM25 aplastaría al coseno aunque α = 0.5. Usamos **min-max por consulta**:
# `(x − mínimo) / (máximo − mínimo)`, que lleva los dos a la escala 0-1.
#
# Separamos dos grupos de consultas para ver que **el mejor α depende del tipo de pregunta**:
# - **exactas:** contienen un código, cifra o nombre propio (`E-47`, `NB-2207`, `$3.600`, "Camila Soto"...).
# - **paráfrasis:** dicen lo mismo con otras palabras ("nació la empresa", "contraseña de internet"...).

# %%
import numpy as np

exactas = [q for q in dataset if q["id"] in {"e04", "e10", "r01", "r04"}] + [
    {"id": "x1", "pregunta": "NB-2207", "fuente": "maquina_vesta_3000.md", "debe_contener": "NB-2207"},
    {"id": "x2", "pregunta": "E-34", "fuente": "maquina_vesta_3000.md", "debe_contener": "Presión de bomba"},
    {"id": "x3", "pregunta": "Técnica Andes", "fuente": "maquina_vesta_3000.md", "debe_contener": "Técnica Andes"},
    {"id": "x4", "pregunta": "¿Qué bebida cuesta $3.600?", "fuente": "menu.md", "debe_contener": "$3.600"},
    {"id": "x5", "pregunta": "¿Qué vale $1.900?", "fuente": "menu.md", "debe_contener": "$1.900"},
    {"id": "x6", "pregunta": "Camila Soto", "fuente": "historia.md", "debe_contener": "Camila Soto"},
]
parafrasis = [q for q in dataset if q["id"] in {"e06", "e08", "e15", "e07", "e14", "r07", "r08", "r09", "r13", "r15", "r16", "r17"}]
textos_trozos = [t["texto"] for t in trozos]
matriz = np.array(embed(textos_trozos))  # vectores de norma 1 → coseno = producto punto
bm25_base = BM25Okapi(corpus_tokens)


def minmax(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)


def mrr_alfa(preguntas: list[dict], alfa: float, normalizar: bool = True) -> float:
    suma = 0.0
    for q in preguntas:
        cos = matriz @ embed(q["pregunta"])[0]
        bm = bm25_base.get_scores(tokenizar(q["pregunta"]))
        puntaje = alfa * minmax(cos) + (1 - alfa) * minmax(bm) if normalizar else alfa * cos + (1 - alfa) * bm
        orden = np.argsort(-puntaje)
        pos = next((i for i, idx in enumerate(orden, start=1) if es_relevante(trozos[idx], q)), None)
        suma += 1 / pos if pos else 0
    return suma / len(preguntas)


alfas = [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
curvas = {"exactas": [mrr_alfa(exactas, a) for a in alfas], "paráfrasis": [mrr_alfa(parafrasis, a) for a in alfas]}
print(f"{'α':>5}{'MRR exactas':>14}{'MRR paráfrasis':>17}")
for i, a in enumerate(alfas):
    print(f"{a:>5.1f}{curvas['exactas'][i]:>14.2f}{curvas['paráfrasis'][i]:>17.2f}")
print(f"\nSin normalizar, α = 0.5 → MRR exactas {mrr_alfa(exactas, 0.5, False):.2f} · paráfrasis {mrr_alfa(parafrasis, 0.5, False):.2f}"
      "  (BM25 domina porque sus números son más grandes)")

fig, ax = plt.subplots(figsize=(6, 3.5))
for nombre, valores in curvas.items():
    ax.plot(alfas, valores, marker="o", label=nombre)
ax.set_xlabel("α  (0 = solo BM25 · 1 = solo vectorial)")
ax.set_ylabel("MRR")
ax.set_ylim(0, 1.05)
ax.set_title("Fusión lineal: el mejor α depende del tipo de pregunta")
ax.legend()
ruta = DIR_SALIDAS / "n5_fusion_alfa.png"
fig.savefig(ruta, dpi=120, bbox_inches="tight")
plt.show()
print("Gráfico guardado en", ruta)

# %% [markdown]
# Lee las dos curvas: las consultas **exactas** prefieren α bajo o medio (BM25 pesa), las de **paráfrasis**
# prefieren α alto (el significado pesa). Un α intermedio es un compromiso. RRF evita elegir α y no
# necesita normalizar, por eso es el valor por defecto en muchos sistemas; la fusión lineal te da un
# "mando" más fino si tienes datos para ajustarlo (¡con preguntas de ajuste distintas de las de prueba!).

# %% [markdown]
# ## 🔎 C. Vectores dispersos en Qdrant: BM25 dentro de la base vectorial
#
# Hasta ahora BM25 vivía en Python (`rank_bm25`), aparte de Qdrant. Qdrant también guarda **vectores
# dispersos** (*sparse vectors*): vectores enormes (una posición por cada palabra posible) donde casi todo
# es 0, así que solo se guardan los pares `{índice: peso}` distintos de 0.
#
# ```
# denso  (bge-m3):  [0.012, -0.031, 0.044, ..., 0.008]      1024 números, todos ≠ 0
# disperso (BM25):  {417: 1.31, 2087: 0.94, 9120: 1.12}     solo las palabras que aparecen
# ```
#
# Guardamos como peso la parte "TF" de BM25 (con k1 y b) y le pedimos a Qdrant que ponga el **IDF** él
# mismo (`modifier=IDF`): así, si agregas trozos, el IDF se actualiza solo. El índice de cada palabra lo
# sacamos de un vocabulario (palabra → número).

# %%
from qdrant_client.models import (Distance, Modifier, PointStruct, SparseVector, SparseVectorParams,
                                  VectorParams)

from comun.base_vectorial import _id_estable, cliente_qdrant

qc = cliente_qdrant()
vocabulario: dict[str, int] = {}
for doc in corpus_tokens:
    for w in doc:
        vocabulario.setdefault(w, len(vocabulario))
largo_medio = sum(len(d) for d in corpus_tokens) / len(corpus_tokens)


def disperso_documento(tokens: list[str], k1: float = 1.5, b: float = 0.75) -> SparseVector:
    pesos = {}
    for w in set(tokens):
        f = tokens.count(w)
        pesos[vocabulario[w]] = f * (k1 + 1) / (f + k1 * (1 - b + b * len(tokens) / largo_medio))
    return SparseVector(indices=list(pesos), values=list(pesos.values()))


def disperso_consulta(texto: str) -> SparseVector:
    indices = sorted({vocabulario[w] for w in tokenizar(texto) if w in vocabulario})
    return SparseVector(indices=indices, values=[1.0] * len(indices))


SPARSE = "n5_sparse"
if qc.collection_exists(SPARSE):
    qc.delete_collection(SPARSE)
qc.create_collection(
    SPARSE,
    vectors_config={"denso": VectorParams(size=matriz.shape[1], distance=Distance.COSINE)},
    sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
)
qc.upsert(SPARSE, points=[
    PointStruct(id=_id_estable(t), vector={"denso": v.tolist(), "bm25": disperso_documento(toks)}, payload=t)
    for t, v, toks in zip(trozos, matriz, corpus_tokens)
])

ejemplo = trozos[next(i for i, t in enumerate(trozos) if "E-47" in t["texto"])]
sv = disperso_documento(tokenizar(ejemplo["texto"]))
inverso = {i: w for w, i in vocabulario.items()}
print(f"Trozo: {ejemplo['seccion']}  (vocabulario total: {len(vocabulario)} palabras = largo 'virtual' del vector disperso)")
print("Vector disperso real (8 pares índice: peso → palabra; los más pesados primero):")
for i, v in sorted(zip(sv.indices, sv.values), key=lambda par: (-par[1], par[0]))[:8]:
    print(f"   {i:>4}: {v:.3f}  → {inverso[i]!r}")
print("(Son solo la parte TF: 'de' o 'la' pesan mucho aquí, pero Qdrant les multiplicará un IDF casi 0.)")
print(f"\nDenso: {matriz.shape[1]} floats × 4 bytes = {matriz.shape[1] * 4} bytes")
print(f"Disperso: {len(sv.indices)} pares × (4 bytes índice + 4 bytes peso) = {len(sv.indices) * 8} bytes")

# %%
def hit_disperso(k: int = 3) -> float:
    aciertos = 0
    for q in dataset:
        puntos = qc.query_points(SPARSE, query=disperso_consulta(q["pregunta"]), using="bm25", limit=k, with_payload=True).points
        aciertos += any(es_relevante(p.payload, q) for p in puntos)
    return aciertos / len(dataset)


print(f"hit@3 BM25 con rank_bm25 (Python):     {hit_bm25(bm25_base, tokenizar):.2f}")
print(f"hit@3 BM25 con vector disperso Qdrant: {hit_disperso():.2f}")
print("(Pueden diferir un poco: Qdrant usa IDF = log(1 + (N − df + 0.5)/(df + 0.5)), que nunca es negativo.)")

# %% [markdown]
# **¿Y bge-m3?** El modelo `bge-m3` original (BAAI, 2024) tiene **tres salidas** a la vez: un vector
# **denso** (el de 1024 que usamos), un vector **disperso** aprendido (un peso por token, parecido a BM25
# pero aprendido) y una salida **multivector** (un vector por token, estilo ColBERT). Por eso se llama
# "M3": *Multi-Functionality, Multi-Linguality, Multi-Granularity*. **Ollama solo expone la salida
# densa**; para las otras dos hay que usar la librería `FlagEmbedding` de BAAI en Python. Aquí
# construimos el disperso con BM25 clásico, que no necesita ningún modelo.

# %% [markdown]
# ## 🔎 D. La híbrida hecha por el servidor: Query API de Qdrant
#
# En `comun.buscar_hibrido` hacemos **dos** peticiones a Qdrant (o una a Qdrant y BM25 en Python) y
# fusionamos en Python. Qdrant puede hacer todo en **una** petición: `prefetch` lanza las dos búsquedas
# dentro del servidor y `query` dice cómo fusionarlas.
#
# ```
# query_points(
#     prefetch=[Prefetch(query=vector_denso, using="denso", limit=20),
#               Prefetch(query=vector_disperso, using="bm25", limit=20)],
#     query=RrfQuery(rrf=Rrf(k=61)),        # o FusionQuery(fusion=Fusion.DBSF)
# )
# ```
#
# **DBSF** (*Distribution-Based Score Fusion*) es otra fusión: normaliza los puntajes de cada lista con su
# media y desviación estándar (media ± 3 desviaciones → 0 a 1) y los suma. Es una fusión lineal con una
# normalización más robusta que min-max.
#
# Comprobemos que el RRF del servidor coincide con `comun.fusion_rrf` aplicado a las mismas dos listas.
# Un detalle que solo se descubre midiendo: Qdrant cuenta las posiciones **desde 0** y calcula
# `1 / (k + posición_desde_0)`. Nuestra fórmula cuenta desde 1: `1 / (60 + posición)`. Para que den
# exactamente lo mismo hay que pedirle al servidor `k = 61` (61 + 0 = 60 + 1). Su valor por defecto es k = 2.

# %%
from qdrant_client.models import Fusion, FusionQuery, Prefetch, Rrf, RrfQuery


def listas_cliente(pregunta: str, vector: list[float], limite: int = 20):
    d = qc.query_points(SPARSE, query=vector, using="denso", limit=limite, with_payload=True).points
    s = qc.query_points(SPARSE, query=disperso_consulta(pregunta), using="bm25", limit=limite, with_payload=True).points
    return [{**p.payload, "score": p.score} for p in d], [{**p.payload, "score": p.score} for p in s]


def hibrida_servidor(pregunta: str, vector: list[float], fusion, k: int = 4, limite: int = 20):
    puntos = qc.query_points(SPARSE, prefetch=[Prefetch(query=vector, using="denso", limit=limite),
                                               Prefetch(query=disperso_consulta(pregunta), using="bm25", limit=limite)],
                             query=fusion, limit=k, with_payload=True).points
    return [{**p.payload, "score": p.score} for p in puntos]


vectores_q = {q["id"]: embed(q["pregunta"])[0].tolist() for q in dataset}  # embeddings una sola vez
coinciden = 0
for q in dataset:
    densa, dispersa = listas_cliente(q["pregunta"], vectores_q[q["id"]])
    cliente = fusion_rrf([densa, dispersa], k=4, constante=60)
    servidor = hibrida_servidor(q["pregunta"], vectores_q[q["id"]], RrfQuery(rrf=Rrf(k=61)))
    mismos_ids = [t["id"] for t in cliente] == [t["id"] for t in servidor]
    mismos_scores = all(abs(a["score"] - b["score"]) < 1e-6 for a, b in zip(cliente, servidor))
    coinciden += mismos_ids and mismos_scores
print(f"RRF del servidor (k=61) = comun.fusion_rrf (constante 60) en {coinciden} de {len(dataset)} preguntas (ids y puntajes).")
q0 = dataset[0]
top = hibrida_servidor(q0["pregunta"], vectores_q[q0["id"]], RrfQuery(rrf=Rrf(k=60)), k=1)[0]
densa, dispersa = listas_cliente(q0["pregunta"], vectores_q[q0["id"]])
pos0 = [next((i for i, t in enumerate(lista) if t["id"] == top["id"]), None) for lista in (densa, dispersa)]
print(f"Prueba con k=60 en el servidor: el 1.º vale {top['score']:.6f}; sus posiciones DESDE 0 son {pos0} → "
      f"Σ 1/(60 + pos) = {sum(1 / (60 + p) for p in pos0 if p is not None):.6f}")
print("(Si alguna difiere, suele ser un empate exacto de puntaje resuelto en distinto orden.)")

for nombre, fusion in [("RRF k=61", RrfQuery(rrf=Rrf(k=61))), ("DBSF", FusionQuery(fusion=Fusion.DBSF))]:
    aciertos = sum(any(es_relevante(t, q) for t in hibrida_servidor(q["pregunta"], vectores_q[q["id"]], fusion)) for q in dataset)
    print(f"hit@4 híbrida en el servidor con {nombre:<9}: {aciertos / len(dataset):.2f}")

t0 = time.perf_counter()
for q in dataset:
    densa, dispersa = listas_cliente(q["pregunta"], vectores_q[q["id"]])
    fusion_rrf([densa, dispersa], k=4)
t_cliente = (time.perf_counter() - t0) / len(dataset) * 1000
t0 = time.perf_counter()
for q in dataset:
    hibrida_servidor(q["pregunta"], vectores_q[q["id"]], RrfQuery(rrf=Rrf(k=61)))
t_servidor = (time.perf_counter() - t0) / len(dataset) * 1000
print(f"\nLatencia media (sin contar el embedding): 2 peticiones + fusión en Python {t_cliente:.1f} ms · "
      f"1 petición con fusión en el servidor {t_servidor:.1f} ms")

# %% [markdown]
# Qué te llevas de D: el servidor hace exactamente la misma cuenta de RRF (cuando le pasas la misma
# constante, ajustada por el "desde 0": `Rrf(k=61)`), te ahorra una ida y
# vuelta por la red y deja todo en un solo lugar. En un corpus de millones de trozos, además, no tienes
# que mantener un índice BM25 aparte en la memoria de tu programa.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Cambia `K = 4` por `K = 2`. ¿Qué modalidad pierde más hit rate?
# 2. En `buscar_hibrido` prueba `candidatos=5` en vez de 20 (llámala tú: `buscar_hibrido(q, k=4, coleccion=COLECCION, candidatos=5)`). ¿Mejora o empeora la híbrida?
# 3. En `mi_fusion_rrf` cambia la constante a 1. ¿Qué pasa con el ejemplo de la teoría? ¿Y con 1000?
# 4. Escribe una pregunta con palabras que **no** aparezcan en los documentos pero con el mismo sentido
#    (ej. "¿cuánto cobran por el brebaje con cardamomo?"). ¿Quién la encuentra, vectorial o BM25?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué BM25 no encuentra "¿En qué fecha nació la empresa?"?
# 2. ¿Por qué RRF usa posiciones y no los scores originales?
# 3. Si la híbrida salió peor que la vectorial en este corpus, ¿significa que nunca hay que usarla?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque compara palabras: el documento dice "fundada" y "Nébula Café", no "nació" ni "empresa".
#    Las únicas coincidencias son palabras comunes con IDF bajo.
# 2. Porque coseno (0 a 1) y BM25 (puede ser 7, 12...) están en escalas distintas; sumarlos directamente
#    haría que BM25 aplastara al coseno. Las posiciones sí son comparables.
# 3. No. Significa que en ESTE corpus y con ESTE modelo no aporta en promedio. Con corpus grandes, muchos
#    códigos o un modelo de embeddings más débil, suele ganar. La decisión se toma midiendo.
#
# </details>
