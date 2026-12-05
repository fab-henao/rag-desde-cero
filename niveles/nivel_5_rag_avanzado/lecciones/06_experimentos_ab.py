# %% [markdown]
# # Lección 6 · Experimentos A/B: chunk, k e híbrida en una tabla
#
# **Objetivo:** juntar todo lo del nivel en un experimento ordenado. Vas a comparar configuraciones
# cambiando **una variable a la vez** (tamaño de trozo, k, tipo de búsqueda), medirlas con el **mismo**
# conjunto de evaluación y decidir con una tabla, mirando calidad **y** costo.
#
# **Tiempo estimado:** 40 minutos.
#
# **Necesitas encendido:** Ollama (con `bge-m3`) y Qdrant. Esta lección no usa el LLM.
#
# ```
#   hipótesis ──► cambiar UNA cosa ──► medir con el mismo conjunto ──► comparar ──► decidir
#       ▲                                                                            │
#       └──────────────────────────── siguiente hipótesis ◄──────────────────────────┘
# ```

# %%
import csv
import json
import re
import sys
import time

import matplotlib.pyplot as plt

from comun import cargar_documentos, modelos_instalados, trocear_documentos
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

from comun.base_vectorial import buscar, buscar_hibrido, indexar

evaluacion = json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
dentro = [q for q in evaluacion if not q.get("fuera_de_dominio")]

# %% [markdown]
# ## 1. Preparar una colección por tamaño de trozo
#
# Para comparar tamaños de trozo necesitamos una colección para cada uno. El solapamiento lo dejamos
# **fijo** en 100 caracteres para cambiar solo una cosa.

# %%
docs = cargar_documentos()
colecciones = {}
for tamano in [300, 600, 800]:
    nombre = f"n5_c{tamano}"
    trozos = trocear_documentos(docs, tamano=tamano, solapamiento=100)
    indexar(trozos, coleccion=nombre, recrear=True)
    colecciones[tamano] = nombre
    largo_medio = sum(len(t["texto"]) for t in trozos) / len(trozos)
    print(f"chunk {tamano}: {len(trozos)} trozos en '{nombre}' (largo medio {largo_medio:.0f} caracteres)")

# %% [markdown]
# ## 2. Una función que mide una configuración completa
#
# Devuelve las métricas de calidad (hit rate, MRR, precision) y dos de costo:
# - **Contexto:** cuántos caracteres le mandaríamos al LLM por pregunta (÷4 ≈ tokens). Más contexto =
#   respuestas más lentas y más riesgo de distraer al modelo.
# - **Latencia:** milisegundos promedio que tarda la búsqueda.

# %%
def es_relevante(trozo: dict, item: dict) -> bool:
    return trozo["fuente"] == item["fuente"] and item["debe_contener"] in trozo["texto"]


def medir(modo: str, tamano: int, k: int) -> dict:
    funcion = buscar if modo == "vectorial" else buscar_hibrido
    suma_hit = suma_rr = suma_precision = suma_caracteres = 0.0
    posiciones = {}
    inicio = time.perf_counter()
    for q in dentro:
        resultados = funcion(q["pregunta"], k=k, coleccion=colecciones[tamano])[:k]
        pos = next((i for i, t in enumerate(resultados, start=1) if es_relevante(t, q)), None)
        posiciones[q["id"]] = pos
        suma_hit += pos is not None
        suma_rr += 1 / pos if pos else 0
        suma_precision += sum(es_relevante(t, q) for t in resultados) / k
        suma_caracteres += sum(len(t["texto"]) for t in resultados)
    n = len(dentro)
    return {
        "modo": modo, "chunk": tamano, "k": k,
        "hit": suma_hit / n, "mrr": suma_rr / n, "precision": suma_precision / n,
        "tokens_contexto": suma_caracteres / n / 4,
        "ms": (time.perf_counter() - inicio) / n * 1000,
        "posiciones": posiciones,
    }


# %% [markdown]
# ## 3. La grilla de experimentos
#
# 3 tamaños × 2 modos × 2 valores de k = 12 configuraciones. Todas sin LLM, así que es rápido.

# %%
filas = [medir(modo, tamano, k) for tamano in [300, 600, 800] for modo in ["vectorial", "hibrida"] for k in [2, 4]]

print(f"{'modo':<10}{'chunk':>6}{'k':>3}{'hit@k':>7}{'MRR':>6}{'prec@k':>8}{'tokens ctx':>11}{'ms':>7}")
for f in filas:
    print(f"{f['modo']:<10}{f['chunk']:>6}{f['k']:>3}{f['hit']:>7.2f}{f['mrr']:>6.2f}{f['precision']:>8.2f}"
          f"{f['tokens_contexto']:>11.0f}{f['ms']:>7.0f}")

DIR_SALIDAS.mkdir(exist_ok=True)
ruta_csv = DIR_SALIDAS / "n5_experimentos.csv"
with ruta_csv.open("w", newline="", encoding="utf-8") as archivo:
    escritor = csv.DictWriter(archivo, fieldnames=["modo", "chunk", "k", "hit", "mrr", "precision", "tokens_contexto", "ms"])
    escritor.writeheader()
    for f in filas:
        escritor.writerow({c: (round(v, 3) if isinstance(v, float) else v) for c, v in f.items() if c != "posiciones"})
print("\nTabla guardada en", ruta_csv)

# %%
fig, ax = plt.subplots(figsize=(9, 4))
etiquetas = [f"{f['modo'][:3]}\nc{f['chunk']} k{f['k']}" for f in filas]
x = range(len(filas))
ax.bar([i - 0.2 for i in x], [f["hit"] for f in filas], width=0.4, label="hit rate@k")
ax.bar([i + 0.2 for i in x], [f["mrr"] for f in filas], width=0.4, label="MRR")
ax.set_xticks(list(x), etiquetas, fontsize=7)
ax.set_ylim(0, 1.1)
ax.set_title("12 configuraciones sobre el mismo conjunto de evaluación")
ax.legend()
ruta_png = DIR_SALIDAS / "n5_experimentos.png"
fig.savefig(ruta_png, dpi=120, bbox_inches="tight")
plt.show()
print("Gráfico guardado en", ruta_png)

# %% [markdown]
# ## 4. ¿La diferencia es real o es ruido?
#
# Con 19 preguntas, **una sola** pregunta vale 1/19 ≈ 0.053 de hit rate. Una diferencia de 0.05 puede ser
# solo una pregunta que cambió de lado. Antes de celebrar, mira **qué preguntas** cambiaron entre dos
# configuraciones (comparación pareada).

# %%
print(f"Una pregunta equivale a {1 / len(dentro):.3f} de hit rate.\n")


def comparar(a: dict, b: dict):
    print(f"A = {a['modo']} c{a['chunk']} k{a['k']}   vs   B = {b['modo']} c{b['chunk']} k{b['k']}")
    cambios = 0
    for qid in a["posiciones"]:
        pa, pb = a["posiciones"][qid], b["posiciones"][qid]
        if pa != pb:
            cambios += 1
            print(f"   {qid}: posición en A = {pa or '✘'}  →  en B = {pb or '✘'}")
    print(f"   Preguntas que cambiaron: {cambios} de {len(a['posiciones'])}\n")


def fila(modo, chunk, k):
    return next(f for f in filas if (f["modo"], f["chunk"], f["k"]) == (modo, chunk, k))


comparar(fila("vectorial", 600, 4), fila("hibrida", 600, 4))   # A/B: solo cambia el modo
comparar(fila("vectorial", 300, 4), fila("vectorial", 800, 4))  # A/B: solo cambia el chunk

# %% [markdown]
# ### 4b. Bootstrap pareado: un intervalo de confianza para la diferencia
#
# Mirar qué preguntas cambiaron está bien, pero ¿cuánta confianza le tenemos a la diferencia? El
# **bootstrap** (Bradley Efron, 1979) responde sin fórmulas: "¿y si hubiéramos tenido OTRAS 19 preguntas
# parecidas?". Simulamos eso **remuestreando** nuestras 19 preguntas con reemplazo (algunas salen 2 veces,
# otras ninguna) y recalculando la diferencia, 1.000 veces:
#
# ```
# preguntas originales:  e01 e02 e03 ... e19            diferencia de hit@4 (A − B) = 0.105
# remuestreo 1:          e07 e07 e12 e02 ... e19         diferencia = 0.158
# remuestreo 2:          e03 e19 e11 e11 ... e05         diferencia = 0.053
# ... (1.000 veces)
# IC 95 % = entre el percentil 2.5 y el 97.5 de esas 1.000 diferencias
# ```
#
# Es **pareado**: en cada remuestreo, A y B se miden sobre las **mismas** preguntas (comparamos A con B
# pregunta a pregunta), que es mucho más sensible que comparar dos promedios sueltos.

# %%
import numpy as np


def hits_por_pregunta(f: dict, ids: list[str]) -> np.ndarray:
    return np.array([1.0 if f["posiciones"][qid] else 0.0 for qid in ids])


def bootstrap_pareado(a: np.ndarray, b: np.ndarray, repeticiones: int = 1000, semilla: int = 0) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    n = len(a)
    return np.array([(a[idx] - b[idx]).mean() for idx in (rng.integers(0, n, n) for _ in range(repeticiones))])


A, B = fila("vectorial", 600, 4), fila("hibrida", 600, 4)
ids_todas = [q["id"] for q in dentro]
# 5 preguntas: una de las que cambian entre A y B + las 4 primeras que no cambian (si tomáramos 5 al azar,
# lo más probable es que ninguna cambie y el bootstrap diría "diferencia 0" con total seguridad... falsa)
distintas = [i for i in ids_todas if bool(A["posiciones"][i]) != bool(B["posiciones"][i])]
iguales = [i for i in ids_todas if i not in distintas]
ids_cinco = distintas[:1] + iguales[:4]
resultados_boot = {}
for nombre, ids in [(f"{len(ids_todas)} preguntas", ids_todas), ("5 preguntas", ids_cinco)]:
    a, b = hits_por_pregunta(A, ids), hits_por_pregunta(B, ids)
    difs = bootstrap_pareado(a, b)
    ic = np.percentile(difs, [2.5, 97.5])
    resultados_boot[nombre] = (difs, ic, (a - b).mean())
    print(f"{nombre:>13}: diferencia observada {(a - b).mean():+.3f} · IC 95 % [{ic[0]:+.3f}, {ic[1]:+.3f}]"
          f" · ancho {ic[1] - ic[0]:.3f} · P(A > B) = {(difs > 0).mean():.2f} · P(A = B) = {(difs == 0).mean():.2f}")

fig, ejes = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
for ax, (nombre, (difs, ic, obs)) in zip(ejes, resultados_boot.items()):
    ax.hist(difs, bins=np.arange(-1.05, 1.1, 0.05), color="tab:blue", alpha=0.8)
    for x in ic:
        ax.axvline(x, color="gray", linestyle="--")
    ax.axvline(0, color="red")
    ax.set_title(f"{nombre}: IC 95 % [{ic[0]:+.2f}, {ic[1]:+.2f}]", fontsize=9)
    ax.set_xlabel("hit@4(A) − hit@4(B) en cada remuestreo")
ejes[0].set_ylabel("veces (de 1.000)")
fig.suptitle("A = vectorial c600 k4 · B = híbrida c600 k4", fontsize=10)
ruta_boot = DIR_SALIDAS / "n5_bootstrap.png"
fig.savefig(ruta_boot, dpi=120, bbox_inches="tight")
plt.show()
print("Gráfico guardado en", ruta_boot)

# %% [markdown]
# Cómo leerlo:
# - **IC 95 %:** el rango donde cae la diferencia en el 95 % de los "mundos posibles". Si incluye el **0**,
#   no puedes descartar que A y B sean iguales.
# - **P(A > B):** en qué fracción de los remuestreos A ganó. Ojo: con hit@4 muchos remuestreos dan
#   **empate exacto** (ninguna de las preguntas que cambian salió sorteada), por eso también mostramos P(A = B).
# - Con **5 preguntas** el intervalo se ensancha: la misma técnica dice "con tan pocos datos, casi cualquier
#   cosa es posible". Más preguntas = intervalos más estrechos (el ancho baja más o menos como 1/√n).

# %% [markdown]
# ## 5. Decidir
#
# Una regla de decisión razonable (¡escríbela **antes** de mirar los resultados!):
# 1. Primero calidad: el mayor hit rate.
# 2. Si empatan, el mayor MRR (el trozo correcto más arriba).
# 3. Si siguen empatados (diferencia < 1 pregunta), el **más barato**: menos tokens de contexto.

# %%
umbral_empate = 1 / len(dentro)
mejor_hit = max(f["hit"] for f in filas)
candidatas = [f for f in filas if mejor_hit - f["hit"] < umbral_empate]
mejor_mrr = max(f["mrr"] for f in candidatas)
candidatas = [f for f in candidatas if mejor_mrr - f["mrr"] < umbral_empate]
elegida = min(candidatas, key=lambda f: f["tokens_contexto"])
print(f"Configuraciones empatadas en calidad: {len(candidatas)}")
for f in candidatas:
    print(f"   {f['modo']:<10} chunk {f['chunk']:>3}  k={f['k']}  hit={f['hit']:.2f}  MRR={f['mrr']:.2f}  tokens={f['tokens_contexto']:.0f}")
print(f"\n👉 Elegida: {elegida['modo']}, chunk {elegida['chunk']}, k={elegida['k']} "
      f"(hit {elegida['hit']:.2f}, MRR {elegida['mrr']:.2f}, ~{elegida['tokens_contexto']:.0f} tokens de contexto)")

# %% [markdown]
# Reflexiones sobre lo que acabas de ver:
# - En este corpus, la búsqueda vectorial con `bge-m3` ya es muy buena; la híbrida no mejora el promedio.
#   Eso **no** significa que la híbrida sea mala: significa que aquí no hace falta. Con otro corpus
#   (miles de códigos de error) la tabla podría salir al revés.
# - Mira el **largo medio** de los trozos en el paso 1: entre chunk 600 y 800 casi no cambia. ¿Por qué?
#   Porque `trocear_markdown` corta primero por secciones (`##`) y las secciones de Nébula Café son cortas:
#   casi ninguna supera los 600 caracteres. Moraleja: antes de experimentar con un parámetro, comprueba
#   que de verdad cambia algo.
# - k=2 puede tener el mismo hit que k=4 con la mitad de tokens: un ahorro gratis si la calidad no cae.
# - Nuestro conjunto tiene 19 preguntas: es pequeño. Si dos configuraciones difieren en una pregunta, no
#   es una diferencia confiable. Para decisiones importantes, amplía el conjunto (50-100 preguntas,
#   incluyendo códigos, preguntas coloquiales y fuera de dominio).
# - Cuidado con el **sobreajuste**: si pruebas 200 configuraciones y eliges la mejor, puede que solo hayas
#   encontrado la que mejor "memoriza" estas 19 preguntas. Guarda preguntas nuevas para confirmar.

# %% [markdown]
# ## 6. Preguntas reservadas: elegir con el AJUSTE, confirmar con la PRUEBA
#
# Si eliges la mejor de 12 configuraciones mirando las mismas 19 preguntas con las que la mides, el número
# que reportas es **optimista**: elegiste justo la que mejor le fue con **esas** preguntas (algo de suerte
# incluida). Es como estudiar con las preguntas exactas del examen.
#
# La práctica correcta separa el conjunto en dos y **no mira** la segunda parte hasta el final:
#
# ```
#   conjunto de AJUSTE (19 oficiales) ──► probar 12 configuraciones ──► elegir UNA
#   conjunto de PRUEBA (20 reservadas) ──────────────────────────────► medir esa UNA, una sola vez
# ```
#
# Las 20 preguntas nuevas están en `datos/evaluacion_reservada.json` (carpeta del nivel 5). Elegimos por
# MRR (el hit@k está casi saturado) con la misma regla de empates de la sección 5.

# %%
from comun.config import DIR_NIVELES

reservadas = json.loads((DIR_NIVELES / "nivel_5_rag_avanzado" / "datos" / "evaluacion_reservada.json").read_text(encoding="utf-8"))["preguntas"]


def posiciones_en(modo: str, tamano: int, k: int, preguntas: list[dict]) -> dict:
    funcion = buscar if modo == "vectorial" else buscar_hibrido
    salida = {}
    for q in preguntas:
        res = funcion(q["pregunta"], k=k, coleccion=colecciones[tamano])[:k]
        salida[q["id"]] = next((i for i, t in enumerate(res, start=1) if es_relevante(t, q)), None)
    return salida


def mrr_de(posiciones: dict, ids: list[str]) -> float:
    return sum(1 / posiciones[i] if posiciones[i] else 0 for i in ids) / len(ids)


for f in filas:  # posiciones en las 39 preguntas (las 19 ya estaban; sumamos las 20 reservadas)
    f["posiciones"].update(posiciones_en(f["modo"], f["chunk"], f["k"], reservadas))
ids_ajuste, ids_prueba = [q["id"] for q in dentro], [q["id"] for q in reservadas]

mejor_mrr_ajuste = max(mrr_de(f["posiciones"], ids_ajuste) for f in filas)
empatadas = [f for f in filas if mejor_mrr_ajuste - mrr_de(f["posiciones"], ids_ajuste) < 1 / len(ids_ajuste)]
ganadora = min(empatadas, key=lambda f: f["tokens_contexto"])
print(f"{'configuración':<24}{'MRR ajuste':>11}{'MRR prueba':>11}")
for f in sorted(filas, key=lambda f: -mrr_de(f["posiciones"], ids_ajuste)):
    marca = "  ← elegida con el ajuste" if f is ganadora else ""
    print(f"{f['modo']:<10} c{f['chunk']} k{f['k']:<6}{mrr_de(f['posiciones'], ids_ajuste):>11.3f}{mrr_de(f['posiciones'], ids_prueba):>11.3f}{marca}")
cambio = mrr_de(ganadora["posiciones"], ids_prueba) - mrr_de(ganadora["posiciones"], ids_ajuste)
print(f"\nLa elegida pasa de MRR {mrr_de(ganadora['posiciones'], ids_ajuste):.3f} (ajuste) a {mrr_de(ganadora['posiciones'], ids_prueba):.3f} (prueba): {cambio:+.3f}")

# %% [markdown]
# Con `bge-m3` y estas preguntas, la elegida no cae en la prueba (incluso puede subir): las reservadas
# resultaron **más fáciles** que las oficiales. Eso también es una lección: si la prueba sube, no significa
# que el sistema mejoró, sino que **los dos conjuntos no tienen la misma dificultad**. Por eso conviene que
# ambos tengan las mismas categorías (códigos, paráfrasis, números...) en proporciones parecidas.
#
# ¿Existe de verdad el optimismo por elegir la mejor? Lo medimos con **200 divisiones al azar** de las 39
# preguntas en dos mitades: en cada una elegimos la mejor de las 12 con una mitad y la medimos en la otra.

# %%
rng = np.random.default_rng(1)
ids_39 = ids_ajuste + ids_prueba
optimismos = []
for _ in range(200):
    orden = rng.permutation(ids_39)
    mitad_a, mitad_b = list(orden[:20]), list(orden[20:])
    elegida = max(filas, key=lambda f: mrr_de(f["posiciones"], mitad_a))
    optimismos.append(mrr_de(elegida["posiciones"], mitad_a) - mrr_de(elegida["posiciones"], mitad_b))
print(f"Optimismo medio (MRR en la mitad usada para elegir − MRR en la otra mitad): {np.mean(optimismos):+.3f}")
print(f"En el {np.mean(np.array(optimismos) > 0):.0%} de las divisiones, la elegida rindió PEOR en la mitad que no vio.")

# %% [markdown]
# Ese número positivo es el **sesgo de selección**: el puntaje de la ganadora en las preguntas que usaste
# para elegirla está inflado en promedio. Aquí es pequeño porque las 12 configuraciones son parecidas y el
# modelo es muy bueno; con 200 configuraciones, un modelo más débil o menos preguntas, crece. Regla: el
# número que publicas es el de las preguntas **reservadas**, medido **una sola vez**.

# %% [markdown]
# ## 7. ¿Cuánto cuesta cada configuración? Llamadas, tokens y segundos
#
# Hasta ahora el costo era "tokens de contexto". Un RAG real también paga **llamadas al LLM antes de
# responder** (reescritura, multi-query, reranking) y la **generación** final. Medimos, por consulta:
#
# - **llamadas al LLM**, **tokens de entrada** (`prompt_eval_count`) y **de salida** (`eval_count`), que
#   Ollama devuelve en cada respuesta, y **segundos**;
# - y lo extrapolamos a **10.000 consultas al día** con un precio editable por millón de tokens.
#
# La calidad (hit@4) se mide con las 19 preguntas; el costo de la **generación** se mide en 5 preguntas y
# se promedia (cuesta casi lo mismo en todas las configuraciones con el mismo k). Son unas 150 llamadas
# cortas al LLM; si no tienes `gemma3:4b`, la sección se salta.

# %%
from comun import modelos_instalados as _modelos
from comun.base_vectorial import fusion_rrf
from comun.config import MODELO_LLM
from comun.llm import cliente_ollama
from comun.rag import construir_mensajes

HAY_LLM = any(m in (MODELO_LLM, f"{MODELO_LLM}:latest") for m in _modelos())
PRECIO_ENTRADA = 0.10  # USD por millón de tokens de entrada (EDITA con el precio de tu proveedor)
PRECIO_SALIDA = 0.40   # USD por millón de tokens de salida
CONSULTAS_DIA = 10_000


class Contador:
    """Acumula llamadas, tokens y segundos de las llamadas al LLM."""

    def __init__(self):
        self.llamadas = self.entrada = self.salida = 0
        self.segundos = 0.0

    def llm(self, mensajes: list[dict], num_predict: int = 200) -> str:
        inicio = time.perf_counter()
        r = cliente_ollama.chat(model=MODELO_LLM, messages=mensajes, options={"temperature": 0, "num_predict": num_predict})
        self.segundos += time.perf_counter() - inicio
        self.llamadas += 1
        self.entrada += r.prompt_eval_count or 0
        self.salida += r.eval_count or 0
        return r.message.content


def rec_vectorial(c: Contador, p: str, k: int):
    return buscar(p, k=k, coleccion=colecciones[600])


def rec_hibrida(c: Contador, p: str, k: int):
    return buscar_hibrido(p, k=k, coleccion=colecciones[600])


def rec_reescritura(c: Contador, p: str, k: int):
    consulta = c.llm([{"role": "user", "content": f"Reescribe como una consulta de búsqueda clara, sin agregar datos. Responde SOLO con la consulta.\n\nPregunta: {p}"}], 60)
    return buscar(consulta.strip(), k=k, coleccion=colecciones[600])


def rec_multiquery(c: Contador, p: str, k: int):
    texto = c.llm([{"role": "user", "content": f"Escribe 3 formas distintas de esta pregunta, una por línea, sin numerar.\n\nPregunta: {p}"}], 120)
    variantes = [l.strip("-•*0123456789. ").strip() for l in texto.splitlines() if l.strip()][:3]
    return fusion_rrf([buscar(v, k=k, coleccion=colecciones[600]) for v in [p] + variantes], k=k)


def rec_rerank(c: Contador, p: str, k: int, candidatos: int = 6):
    lista = buscar(p, k=candidatos, coleccion=colecciones[600])
    notas = []
    for t in lista:
        r = c.llm([{"role": "user", "content": f"Pregunta: {p}\nTrozo: {t['texto']}\n¿Cuánto ayuda el trozo (0-10)? Responde solo el número."}], 5)
        m = re.search(r"\d+", r)
        notas.append(int(m.group()) if m else 0)
    return [t for _, t in sorted(zip(notas, lista), key=lambda par: -par[0])][:k]


pipelines = {
    "vectorial k=2": (rec_vectorial, 2), "vectorial k=4": (rec_vectorial, 4), "híbrida k=4": (rec_hibrida, 4),
    "reescritura + vect. k=4": (rec_reescritura, 4), "multi-query k=4": (rec_multiquery, 4),
    "rerank 6→4": (rec_rerank, 4),
}
costos = []
if HAY_LLM:
    for nombre, (recuperar, k) in pipelines.items():
        pre, gen = Contador(), Contador()
        aciertos, inicio = 0, time.perf_counter()
        for i, q in enumerate(dentro):
            trozos_q = recuperar(pre, q["pregunta"], k)
            aciertos += any(es_relevante(t, q) for t in trozos_q)
            if i < 5:  # generación medida en 5 preguntas
                gen.llm(construir_mensajes(q["pregunta"], trozos_q), 200)
        n = len(dentro)
        busqueda_s = (time.perf_counter() - inicio - gen.segundos) / n
        fila_c = {
            "config": nombre, "hit": aciertos / n,
            "llamadas": pre.llamadas / n + 1,
            "entrada": pre.entrada / n + gen.entrada / 5, "salida": pre.salida / n + gen.salida / 5,
            "segundos": busqueda_s + gen.segundos / 5,
        }
        fila_c["usd_dia"] = CONSULTAS_DIA * (fila_c["entrada"] * PRECIO_ENTRADA + fila_c["salida"] * PRECIO_SALIDA) / 1e6
        fila_c["horas_gpu_dia"] = CONSULTAS_DIA * fila_c["segundos"] / 3600
        costos.append(fila_c)
    print(f"{'configuración':<25}{'hit@4':>6}{'llamadas':>9}{'tok. entrada':>13}{'tok. salida':>12}{'s/consulta':>11}"
          f"{'USD/día':>9}{'h de GPU/día':>13}")
    for c in costos:
        print(f"{c['config']:<25}{c['hit']:>6.2f}{c['llamadas']:>9.1f}{c['entrada']:>13.0f}{c['salida']:>12.0f}{c['segundos']:>11.2f}"
              f"{c['usd_dia']:>9.2f}{c['horas_gpu_dia']:>13.1f}")
    print(f"\n(Extrapolado a {CONSULTAS_DIA:,} consultas/día con USD {PRECIO_ENTRADA}/M de entrada y {PRECIO_SALIDA}/M de salida."
          " En local no pagas tokens, pero pagas GPU: mira la última columna.)")

    fig, ax = plt.subplots(figsize=(7, 4))
    for c in costos:
        ax.scatter(c["usd_dia"], c["hit"], s=60)
        ax.annotate(c["config"], (c["usd_dia"], c["hit"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel(f"USD por día ({CONSULTAS_DIA:,} consultas)")
    ax.set_ylabel("hit@4 (19 preguntas)")
    ax.set_ylim(min(c["hit"] for c in costos) - 0.1, 1.05)
    ax.set_title("Calidad vs costo: lo ideal es arriba a la izquierda")
    ruta_costo = DIR_SALIDAS / "n5_calidad_vs_costo.png"
    fig.savefig(ruta_costo, dpi=120, bbox_inches="tight")
    plt.show()
    print("Gráfico guardado en", ruta_costo)
else:
    print(f"(Se salta: falta el LLM '{MODELO_LLM}'.)")

# %% [markdown]
# Sobre los **segundos**: dependen de la GPU y de qué más la esté usando. En la máquina donde se escribió
# esta lección había otros modelos cargándose a la vez y salieron muy ruidosos (incluso al revés de lo
# esperable). Las **llamadas** y los **tokens** sí son fiables: son los que deciden el costo en una API de pago.
#
# Lo que muestra la dispersión: las configuraciones con pasos de LLM **antes** de buscar (reescritura,
# multi-query, reranking) multiplican llamadas y tokens. El reranking es el más caro (una llamada por
# candidato). Si no suben la calidad (y aquí, con `bge-m3` ya cerca de 1.0, no hay margen), son gasto puro.
# Una configuración que está **más abajo y más a la derecha** que otra (peor y más cara) se descarta sin
# discusión; entre las demás, decides cuánto pagas por cada punto de calidad.

# %% [markdown]
# ---
# ## 🔎 Profundizar (opcional): ¿cuánto tarda de verdad una búsqueda? Percentiles p50/p95/p99
#
# Puedes saltarte esta parte. La latencia **media** engaña: si 1 de cada 100 consultas tarda 2 segundos,
# la media apenas se mueve, pero ese usuario se va. Por eso se reportan **percentiles**:
#
# - **p50** (mediana): la mitad de las consultas tarda menos que esto.
# - **p95** / **p99**: el 95 % / 99 % tarda menos; mide la "cola lenta".
#
# Benchmark honesto: **500 consultas**, descartando un **calentamiento** (las primeras consultas cargan el
# modelo y llenan cachés), y separando el tiempo en **embedding** (Ollama), **búsqueda** (lo que Qdrant dice
# que tardó, campo `time` de la respuesta REST) y **red + serialización** (el resto).

# %%
import httpx
from qdrant_client import QdrantClient

from comun import embed
from comun.config import QDRANT_URL

consultas_base = [q["pregunta"] for q in dentro + reservadas]
consultas = [f"{consultas_base[i % len(consultas_base)]} ({i})" for i in range(500)]  # 500 textos distintos
CALENTAMIENTO = 20
for c in consultas[:CALENTAMIENTO]:
    embed(c)

t_embed, t_busqueda, t_red, vectores_bench = [], [], [], []
# 127.0.0.1 y no "localhost": en Windows, "localhost" prueba antes IPv6 y añade decenas de ms (lo medimos abajo)
url = f"{QDRANT_URL.replace('localhost', '127.0.0.1')}/collections/{colecciones[600]}/points/query"
with httpx.Client() as http:
    for c in consultas:
        t0 = time.perf_counter()
        v = embed(c)[0].tolist()
        t1 = time.perf_counter()
        r = http.post(url, json={"query": v, "limit": 4, "with_payload": False}).json()
        t2 = time.perf_counter()
        servidor = r["time"]  # segundos que Qdrant dice que tardó en buscar
        t_embed.append((t1 - t0) * 1000)
        t_busqueda.append(servidor * 1000)
        t_red.append((t2 - t1 - servidor) * 1000)
        vectores_bench.append(v)


def pct(x) -> str:
    return " · ".join(f"p{p} {np.percentile(x, p):6.1f}" for p in (50, 95, 99))


total = np.array(t_embed) + np.array(t_busqueda) + np.array(t_red)
print(f"500 consultas, una a una (ms):")
print(f"   embedding      {pct(t_embed)}")
print(f"   búsqueda       {pct(t_busqueda)}")
print(f"   red + serial.  {pct(t_red)}")
print(f"   TOTAL          {pct(total)}")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(total, bins=50, color="tab:blue")
for p, color in [(50, "green"), (95, "orange"), (99, "red")]:
    ax.axvline(np.percentile(total, p), color=color, linestyle="--", label=f"p{p} = {np.percentile(total, p):.0f} ms")
ax.set_xlabel("ms por consulta (embedding + red + búsqueda)")
ax.set_ylabel("consultas")
ax.legend()
ax.set_title("Latencia de 500 consultas (sin calentamiento)")
ruta_lat = DIR_SALIDAS / "n5_latencia.png"
fig.savefig(ruta_lat, dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# Dos optimizaciones típicas, medidas:
# 1. **Lotes de 32:** pedir 32 embeddings en una sola llamada en vez de 32 llamadas (sirve al indexar o si
#    llegan muchas consultas a la vez).
# 2. **gRPC en vez de REST:** Qdrant también habla gRPC (puerto 6334), un protocolo binario más compacto
#    que JSON. `QdrantClient(..., prefer_grpc=True)`.

# %%
inicio = time.perf_counter()
for c in consultas[:256]:
    embed(c)
uno_a_uno = (time.perf_counter() - inicio) / 256 * 1000
inicio = time.perf_counter()
for i in range(0, 256, 32):
    embed(consultas[i:i + 32])
en_lotes = (time.perf_counter() - inicio) / 256 * 1000
print(f"Embedding: uno a uno {uno_a_uno:.1f} ms/consulta · en lotes de 32 {en_lotes:.1f} ms/consulta ({uno_a_uno / en_lotes:.1f}× más rápido)")

with httpx.Client() as http:
    for nombre_host in ["localhost", "127.0.0.1"]:
        u = f"{QDRANT_URL.replace('localhost', nombre_host)}/collections/{colecciones[600]}/points/query"
        tiempos = []
        for v in vectores_bench[:120]:
            t0 = time.perf_counter()
            http.post(u, json={"query": v, "limit": 4, "with_payload": False})
            tiempos.append((time.perf_counter() - t0) * 1000)
        print(f"REST directo a {nombre_host:<10}: {pct(tiempos[CALENTAMIENTO:])} ms")

resultados_proto = {}
for nombre, cliente in [("REST (qdrant-client)", QdrantClient(url=QDRANT_URL)),
                        ("gRPC (qdrant-client)", QdrantClient(url=QDRANT_URL, prefer_grpc=True, grpc_port=6334))]:
    try:
        for v in vectores_bench[:CALENTAMIENTO]:
            cliente.query_points(colecciones[600], query=v, limit=4)
        tiempos = []
        for v in vectores_bench:
            t0 = time.perf_counter()
            cliente.query_points(colecciones[600], query=v, limit=4)
            tiempos.append((time.perf_counter() - t0) * 1000)
        resultados_proto[nombre] = tiempos
        print(f"Búsqueda vía {nombre}: {pct(tiempos)} ms")
    except Exception as e:
        print(f"(No se pudo medir {nombre}: {type(e).__name__}. ¿Está publicado el puerto 6334 en docker-compose?)")

# %% [markdown]
# Lectura (tus números dependen de tu máquina y de qué más esté usando la GPU):
# - El **embedding** domina el tiempo: la búsqueda en Qdrant sobre 40 puntos tarda fracciones de
#   milisegundo. Con millones de puntos la búsqueda crece (HNSW, nivel 3), pero el embedding sigue pesando.
# - Los **lotes** abaratan mucho el embedding por texto (la GPU procesa varios a la vez).
# - La "red" entre procesos de la misma máquina puede costar más que la búsqueda: en esta máquina, la misma
#   petición REST tardó ≈ 44 ms con `localhost` y ≈ 1.5 ms con `127.0.0.1` (Windows intenta antes IPv6).
#   Es el mismo motivo por el que `comun.config` usa `127.0.0.1` para Ollama. Un benchmark sin desglose
#   habría culpado a Qdrant de algo que era del sistema operativo.
# - **gRPC** (binario) ahorra serialización JSON; aquí la búsqueda vía gRPC salió en ≈ 1 ms frente a ≈ 15 ms del
#   cliente REST. Con 1 consulta por segundo da igual; con miles por segundo, no.
# - Mira siempre el **p95/p99**: los picos vienen de cosas ajenas a tu código (otro programa usando la GPU,
#   el recolector de basura de Python, Ollama descargando un modelo de la memoria).

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Agrega el tamaño 200 a la grilla. ¿Mejora o empeora? ¿Por qué crees que pasa?
# 2. Cambia el solapamiento a 0 para todos los tamaños. ¿Cambia la tabla?
# 3. Cambia la regla de decisión para priorizar el MRR antes que el hit. ¿Cambia la elegida?
# 4. Agrega una columna "híbrida con candidatos=5" (`buscar_hibrido(..., candidatos=5)`). ¿Mejora la híbrida?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué hay que cambiar una sola variable a la vez?
# 2. Con 19 preguntas, ¿cuánto vale una pregunta en hit rate? ¿Qué implica eso?
# 3. ¿Por qué conviene escribir la regla de decisión antes de ver los resultados?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque si cambias dos cosas y la métrica mejora, no sabes cuál de las dos fue la causa (o si una
#    mejoró y la otra empeoró).
# 2. 1/19 ≈ 0.053. Diferencias de ese tamaño pueden ser una sola pregunta y no son concluyentes.
# 3. Para no acomodar la regla a lo que "queremos" que gane (sesgo de confirmación) y para que la
#    decisión sea reproducible por otra persona.
#
# </details>
