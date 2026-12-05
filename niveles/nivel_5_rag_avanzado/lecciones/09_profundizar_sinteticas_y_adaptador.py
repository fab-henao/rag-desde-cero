# %% [markdown]
# # 🔎 Lección 9 (opcional) · Preguntas sintéticas y un adaptador lineal
#
# **Esta lección es de profundización: no hace falta para el examen principal del nivel.** Abre dos cajas
# negras que aparecen en cuanto quieres evaluar o mejorar un RAG "en serio":
#
# 1. **Preguntas sintéticas:** pedirle al LLM que escriba preguntas a partir de los trozos para tener un
#    conjunto de evaluación grande sin escribirlo a mano. ¿Sirven? ¿Engañan?
# 2. **Adaptador lineal:** "ajustar" el modelo de embeddings sin reentrenarlo, aprendiendo una matriz W
#    con mínimos cuadrados. Y ver con tus propios ojos el **sobreajuste**.
#
# **Tiempo estimado:** 40 minutos. **Necesitas:** Ollama (`bge-m3` y `gemma3:4b`) y Qdrant.

# %%
import json
import sys

import numpy as np

from comun import buscar_bm25, cargar_documentos, embed, modelos_instalados, tokenizar, trocear_documentos
from comun.config import ARCHIVO_EVALUACION, DIR_NIVELES, MODELO_LLM

DIR_NIVEL = DIR_NIVELES / "nivel_5_rag_avanzado"
try:
    instalados = set(modelos_instalados())
except Exception:
    print("❌ No puedo conectar con Ollama. Ábrelo y vuelve a correr la lección.")
    sys.exit(1)
if not any(m.startswith("bge-m3") for m in instalados):
    print("❌ Falta bge-m3 (ollama pull bge-m3).")
    sys.exit(1)
HAY_LLM = MODELO_LLM in instalados or f"{MODELO_LLM}:latest" in instalados
try:
    from comun.base_vectorial import buscar, buscar_hibrido, indexar

    COLECCION = "n5_c600"
    trozos = trocear_documentos(cargar_documentos(), tamano=600, solapamiento=100)
    indexar(trozos, coleccion=COLECCION, recrear=True)
except Exception:
    print("❌ No puedo conectar con Qdrant (docker compose up -d).")
    sys.exit(1)
oficiales = [q for q in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"] if not q.get("fuera_de_dominio")]
reservadas = json.loads((DIR_NIVEL / "datos" / "evaluacion_reservada.json").read_text(encoding="utf-8"))["preguntas"]
print(f"✅ Listo: {len(trozos)} trozos, {len(oficiales)} preguntas oficiales, {len(reservadas)} reservadas."
      + ("" if HAY_LLM else f" (Falta {MODELO_LLM}: se saltan las preguntas sintéticas.)"))

# %% [markdown]
# ## Parte 1 · 30 preguntas sintéticas, una por trozo
#
# Le damos al LLM un trozo y le pedimos **una** pregunta que ese trozo responda, con un esquema JSON para
# leerla sin regex (lección 3). La relevancia es automática: el trozo correcto es **el que la generó**.

# %%
from comun.llm import cliente_ollama

ESQUEMA = {"type": "object", "properties": {"pregunta": {"type": "string"}}, "required": ["pregunta"]}
PROMPT = """Lee este trozo de un documento interno de Nébula Café y escribe UNA pregunta que un cliente o
trabajador haría y que este trozo responde. Devuelve JSON con la clave "pregunta".

TROZO:
\"\"\"{texto}\"\"\""""

elegidos = [t for t in trozos if len(t["texto"]) > 200][:30]
sinteticas = []
if HAY_LLM:
    for i, t in enumerate(elegidos):
        r = cliente_ollama.chat(model=MODELO_LLM, messages=[{"role": "user", "content": PROMPT.format(texto=t["texto"])}],
                                format=ESQUEMA, options={"temperature": 0})
        sinteticas.append({"id": f"g{i:02d}", "pregunta": json.loads(r.message.content)["pregunta"], "id_trozo": t["id"]})
    for s in sinteticas[:5]:
        print(f"{s['id']}: {s['pregunta']}")
    print("...")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# ### ¿Cuántas palabras comparten la pregunta y su trozo?
#
# Medimos el **solapamiento léxico**: fracción de las palabras de la pregunta (sin las muy comunes) que
# aparecen tal cual en el trozo relevante. Lo comparamos con las preguntas oficiales (escritas por una
# persona) y con las reservadas de categoría "paráfrasis" (escritas a propósito con otras palabras).

# %%
VACIAS = set("a al de del el en es la las lo los me mi para por que se un una y o con como cual cuanto cuantos cuantas donde".split())


def solapamiento(pregunta: str, texto: str) -> float:
    palabras = [w for w in tokenizar(pregunta) if w not in VACIAS]
    en_trozo = set(tokenizar(texto))
    return sum(w in en_trozo for w in palabras) / len(palabras) if palabras else 0.0


def es_relevante(t: dict, q: dict) -> bool:
    if "id_trozo" in q:
        return t["id"] == q["id_trozo"]
    return t["fuente"] == q["fuente"] and q["debe_contener"] in t["texto"]


def solapamiento_medio(preguntas: list[dict]) -> float:
    valores = []
    for q in preguntas:
        relevante = next(t for t in trozos if es_relevante(t, q))
        valores.append(solapamiento(q["pregunta"], relevante["texto"]))
    return float(np.mean(valores))


parafrasis = [q for q in reservadas if q["categoria"] == "parafrasis"]
conjuntos = {"sintéticas (LLM)": sinteticas, "oficiales (persona)": oficiales, "paráfrasis (reservadas)": parafrasis}
for nombre, preguntas in conjuntos.items():
    if preguntas:
        print(f"{nombre:<25} solapamiento léxico medio: {solapamiento_medio(preguntas):.0%}")

# %% [markdown]
# ### ¿Cambia el ranking de buscadores?
#
# Medimos hit@5 y MRR de tres buscadores en los tres conjuntos.

# %%
buscadores = {
    "vectorial": lambda p: buscar(p, k=5, coleccion=COLECCION),
    "BM25": lambda p: buscar_bm25(p, k=5, coleccion=COLECCION),
    "híbrida": lambda p: buscar_hibrido(p, k=5, coleccion=COLECCION),
}


def medir(preguntas: list[dict], funcion) -> tuple[float, float]:
    hit = rr = 0.0
    for q in preguntas:
        pos = next((i for i, t in enumerate(funcion(q["pregunta"]), start=1) if es_relevante(t, q)), None)
        hit += pos is not None
        rr += 1 / pos if pos else 0
    return hit / len(preguntas), rr / len(preguntas)


print(f"{'conjunto':<25}" + "".join(f"{b:>18}" for b in buscadores))
tabla = {}
for nombre, preguntas in conjuntos.items():
    if not preguntas:
        continue
    tabla[nombre] = {b: medir(preguntas, f) for b, f in buscadores.items()}
    print(f"{nombre:<25}" + "".join(f"   hit {h:.2f} MRR {m:.2f}" for h, m in tabla[nombre].values()))
for indice, metrica in [(0, "hit@5"), (1, "MRR")]:
    for nombre, fila in tabla.items():
        orden = sorted(fila, key=lambda b: -fila[b][indice])
        print(f"Ranking por {metrica:<5} en {nombre:<25}: {' > '.join(orden)}")

# %% [markdown]
# Qué pasó en esta máquina (compara con tu tabla):
# - Las preguntas sintéticas **copian más palabras del trozo** (el LLM lo tiene delante al escribir):
#   ≈ 50 % de solapamiento contra ≈ 43 % de las oficiales y ≈ 38 % de las paráfrasis.
# - Eso **favorece a BM25**: por hit@5, en las sintéticas el orden fue híbrida > BM25 > vectorial, y en
#   las oficiales vectorial > híbrida > BM25. **El ranking se invirtió** según con qué conjunto mediste.
#   (Por MRR la vectorial siguió primera: la elección de la métrica también cambia la conclusión.)
# - Además, el LLM escribió preguntas genéricas como "¿Qué es Nébula Café?", que varios trozos responden:
#   con la regla "el relevante es el trozo que la generó", la vectorial "falla" aunque traiga un trozo útil.
# - Moraleja: las preguntas sintéticas sirven para tener **volumen** (y para pillar regresiones), pero
#   miden un mundo más fácil y más "literal" que el real. Mézclalas con preguntas de personas reales,
#   pide al LLM que **no use las palabras del trozo**, y revisa una muestra a mano.

# %% [markdown]
# ## Parte 2 · Un adaptador lineal sobre bge-m3 (y el sobreajuste en directo)
#
# ¿Se puede "mejorar" `bge-m3` para nuestro dominio sin reentrenarlo? Una idea sencilla: aprender una
# matriz W (1024 × 1024) que transforme el vector de la **pregunta** para acercarlo al de su **trozo**:
#
# ```
# vector_pregunta · W  ≈  vector_trozo_relevante
# W = argmin ‖Q·W − D‖²            (mínimos cuadrados: Q = preguntas apiladas, D = sus trozos)
# ```
#
# Esto es un pariente muy simple del **ajuste fino** (*fine-tuning*, ver `uv run curso glosario fine-tuning`):
# no tocamos el modelo, solo agregamos una capa lineal después. Entrenamos con las 19 oficiales (más las
# sintéticas si las hay) y probamos con las 20 reservadas, que W nunca vio.
#
# Con 1024 × 1024 ≈ 1 millón de números para ajustar y unas decenas de ejemplos, W puede **memorizar**.
# Por eso probamos también una versión con **regularización** (*ridge*): castigamos que W se aleje de la
# identidad I (la matriz que no cambia nada), con un peso α:
#
# ```
# W = argmin ‖Q·W − D‖² + α·‖W − I‖²   →   W = I + (QᵀQ + α·I)⁻¹ · Qᵀ(D − Q)
# α = 0: mínimos cuadrados puros (memoriza) · α grande: W ≈ I (no cambia nada)
# ```

# %%
entrenamiento = oficiales + sinteticas
prueba = reservadas
M = np.array(embed([t["texto"] for t in trozos]))  # 40 × 1024, norma 1


def vector_relevante(q: dict) -> np.ndarray:
    return M[next(i for i, t in enumerate(trozos) if es_relevante(t, q))]


Q_ent = np.array(embed([q["pregunta"] for q in entrenamiento]))
D_ent = np.array([vector_relevante(q) for q in entrenamiento])
Q_pru = np.array(embed([q["pregunta"] for q in prueba]))


def ajustar(alfa: float) -> np.ndarray:
    d = Q_ent.shape[1]
    if alfa == 0:
        return np.linalg.lstsq(Q_ent, D_ent, rcond=None)[0]  # solución de mínimos cuadrados (norma mínima)
    return np.eye(d) + np.linalg.solve(Q_ent.T @ Q_ent + alfa * np.eye(d), Q_ent.T @ (D_ent - Q_ent))


def hit_con(W, Q: np.ndarray, preguntas: list[dict], k: int = 5) -> float:
    Qt = Q if W is None else Q @ W
    Qt = Qt / np.linalg.norm(Qt, axis=1, keepdims=True)
    aciertos = 0
    for fila, q in zip(Qt @ M.T, preguntas):
        aciertos += any(es_relevante(trozos[i], q) for i in np.argsort(-fila)[:k])
    return aciertos / len(preguntas)


print(f"Ejemplos de entrenamiento: {len(entrenamiento)} · números en W: {Q_ent.shape[1] ** 2:,}")
print(f"{'adaptador':<26}{'hit@5 entrenamiento':>20}{'hit@5 prueba':>14}")
print(f"{'sin adaptador':<26}{hit_con(None, Q_ent, entrenamiento):>20.2f}{hit_con(None, Q_pru, prueba):>14.2f}")
for alfa in [0, 0.1, 1.0]:
    W = ajustar(alfa)
    print(f"{'W con α = ' + str(alfa):<26}{hit_con(W, Q_ent, entrenamiento):>20.2f}{hit_con(W, Q_pru, prueba):>14.2f}")

# %% [markdown]
# Lee la tabla de arriba abajo:
# - Con **α = 0**, W acierta (casi) todo en entrenamiento: aprendió de memoria "esta pregunta → este trozo".
#   En la **prueba** se desploma, porque para preguntas nuevas W es una deformación sin sentido del espacio.
#   Eso es **sobreajuste**: rendimiento perfecto en lo visto, malo en lo nuevo.
# - Con regularización, W se queda cerca de la identidad y el daño en la prueba es menor; pero con tan
#   pocos ejemplos no supera al modelo sin adaptador (`bge-m3` ya es muy bueno aquí).
# - Los adaptadores y el ajuste fino de verdad funcionan con **miles** de pares (pregunta, trozo) y
#   siempre se evalúan con preguntas reservadas. Si tu "mejora" solo se ve en entrenamiento, no es mejora.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Cambia el `PROMPT` para pedir "una pregunta que NO use ninguna palabra del trozo". ¿Baja el solapamiento? ¿Cambia el ranking?
# 2. Entrena el adaptador solo con las sintéticas y prueba con las oficiales. ¿Y al revés?
# 3. Prueba α = 10 y α = 100. ¿Hacia qué valor tiende el hit@5 de prueba? ¿Por qué?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué las preguntas sintéticas favorecen a BM25?
# 2. ¿Cómo reconoces el sobreajuste en una tabla de resultados?
# 3. ¿Qué hace la regularización con la matriz W?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque el LLM escribe la pregunta mirando el trozo y reutiliza sus palabras; BM25 premia justo esas
#    coincidencias literales. Un usuario real no tiene el trozo delante y usa otras palabras.
# 2. Rendimiento muy alto en los datos de entrenamiento y claramente peor en datos reservados que el
#    modelo nunca vio.
# 3. La empuja a parecerse a la identidad (no cambiar nada), así no puede deformar el espacio para
#    memorizar cada ejemplo; cuanto mayor α, más conservadora.
#
# </details>
