# %% [markdown]
# # Lección 6 · Mini evaluación: ¿la frase correcta quedó primera?
#
# **Objetivo:** dejar de juzgar un modelo "a ojo" con un par de ejemplos y **medirlo**. Armamos un
# mini set de 15 preguntas con la frase de Nébula Café que las responde, las mezclamos con 20 frases
# distractoras y contamos cuántas veces la correcta queda **primera** (top-1) o **entre las 3 primeras**
# (top-3). Después usamos esa misma vara para comparar modelos y comprobar dos ideas del README:
# los prefijos de `nomic-embed-text` y que **más dimensiones no significa mejor búsqueda**.
#
# **Tiempo estimado:** 25 minutos.
#
# **Qué necesitas encendido:** Ollama con `bge-m3`. Opcional: `nomic-embed-text`, `all-minilm`
# y `qwen3-embedding:4b` para la comparación (si faltan, esa parte se salta con un aviso).

# %%
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from comun import embed, modelos_instalados
from comun.config import DIR_SALIDAS, MODELO_EMBEDDINGS

DIR_SALIDAS.mkdir(exist_ok=True)
try:
    instalados = modelos_instalados()
except Exception as error:
    sys.exit(f"No pude conectar con Ollama ({error}). Ábrelo (o ejecuta `ollama serve`) y vuelve a intentarlo.")
print("Ollama responde. Modelo principal:", MODELO_EMBEDDINGS)

# %% [markdown]
# ## 1. El mini set: 15 preguntas, 34 frases
#
# Cada pregunta trae la frase que la responde (sacada de `datos/documentos/`). A propósito mezclamos
# preguntas fáciles con algunas difíciles: sin palabras en común, en inglés, con negación ("no tienen
# cafeína") y con distractoras "trampa" del mismo tema (otro precio, otro código de error...).

# %%
PARES = [
    ("¿Se puede entrar con mascotas?", "Se admiten perros y gatos con correa."),
    ("Can I bring my dog?", "Se admiten perros y gatos con correa."),
    ("¿Cuánto sale un espresso?", "El espresso vale $1.800."),
    ("¿Puedo pedir vacaciones para Navidad?", "No se pueden tomar vacaciones entre el 15 y el 31 de diciembre."),
    ("¿Qué hago si la máquina marca E-47?", "E-47: Fallo del caudalímetro del grupo 2."),
    ("¿Qué bebidas no tienen cafeína?", "Chocolate caliente de la casa: $2.800."),
    ("Mi café sale aguado y muy rápido, ¿qué ajusto?", "Si la extracción dura menos de 25 segundos, muele más fino."),
    ("¿Cada cuánto se limpia la caldera?", "La caldera se descalcifica una vez al mes."),
    ("¿A quién llamo si se rompe la cafetera?", "El servicio técnico es Técnica Andes."),
    ("¿Qué uniforme me dan al entrar?", "Al ingresar se entregan 3 delantales azul medianoche."),
    ("¿Cómo pido un cambio de turno?", "Los cambios de turno se solicitan en la app interna Constelación."),
    ("¿Hay algún evento de astronomía?", "Cada primer viernes del mes hay una Noche de Estrellas."),
    ("¿Dónde puedo cargar mi computador?", "Todos los locales tienen enchufes en la barra larga."),
    ("¿Cuánto dura la capacitación inicial?", "La capacitación Programa Telescopio dura 3 semanas."),
    ("¿Hasta qué hora sirven desayuno?", "El desayuno se sirve de lunes a viernes hasta las 11:30."),
]
DISTRACTORAS = [
    "El Café Aurora cuesta $3.900.", "Un latte cuesta $3.000.",
    "Agujero Negro: doble espresso con un toque de chocolate amargo 85 %.", "Shot extra de espresso: $700.",
    "Cada persona tiene 15 días hábiles de vacaciones al año.", "E-12: Temperatura de caldera baja.",
    "E-34: Presión de bomba sobre 11 bar.", "La extracción del espresso debe durar entre 27 y 30 segundos.",
    "El agua debe estar a 93 °C.", "Las licencias médicas se suben a la app Constelación.",
    "El turno de mañana va de 7:00 a 15:00.", "El logo es una taza con una espiral de vapor que forma una galaxia.",
    "El wifi es gratuito y la clave viene en el ticket.", "Las reservas son solo para grupos de 6 personas o más.",
    "Hay una bebida gratis por turno trabajado.", "Los portafiltros se remojan los domingos durante 20 minutos.",
    "El Alfajor Lunar contiene gluten y lácteos.", "Por cada $1.000 de compra se acumula 1 órbita.",
    "Las propinas se reparten los lunes entre todo el equipo.", "Quien trae su propio termo recibe $200 de descuento.",
]
respuestas_unicas = list(dict.fromkeys(f for _, f in PARES))  # sin repetir (dos preguntas comparten respuesta)
FRASES = respuestas_unicas + DISTRACTORAS
PREGUNTAS = [p for p, _ in PARES]
CORRECTAS = [FRASES.index(f) for _, f in PARES]
print(f"{len(PREGUNTAS)} preguntas y {len(FRASES)} frases candidatas "
      f"({len(respuestas_unicas)} respuestas + {len(DISTRACTORAS)} distractoras).")
print(f"Si eligiéramos al azar: top-1 ≈ {1 / len(FRASES):.0%}, top-3 ≈ {3 / len(FRASES):.0%}.")

# %% [markdown]
# ## 2. Las tres funciones de la evaluación
#
# Son las mismas que programarás en el **ejercicio 2.5** (aquí ya resueltas para usarlas):
#
# - `posicion_correcta(fila, c)`: puesto de la frase correcta = 1 + cuántas frases le ganan.
# - `tasa_top_k(sims, correctas, k)`: fracción de preguntas con la correcta en el puesto k o mejor.
# - `fallos_top1(...)`: qué preguntas fallaron y qué eligió el modelo en su lugar.

# %%
def posicion_correcta(fila, indice_correcto: int) -> int:
    fila = np.asarray(fila, dtype=float)
    return int(np.sum(fila > fila[indice_correcto])) + 1


def tasa_top_k(sims, correctas, k: int) -> float:
    return float(np.mean([posicion_correcta(fila, c) <= k for fila, c in zip(sims, correctas)]))


def matriz_similitudes(modelo: str, prefijo_consulta: str = "", prefijo_documento: str = "") -> np.ndarray:
    """Similitud coseno (preguntas × frases) con el modelo indicado."""
    q = embed([prefijo_consulta + p for p in PREGUNTAS], modelo=modelo)
    d = embed([prefijo_documento + f for f in FRASES], modelo=modelo)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    return q @ d.T


# %% [markdown]
# ## 3. Medir bge-m3
#
# Calculamos la matriz de similitudes (15 × 34), las tasas top-1 y top-3 y, lo más útil, **los fallos**:
# qué eligió el modelo en lugar de la correcta y en qué puesto quedó la correcta.

# %%
sims_bge = matriz_similitudes(MODELO_EMBEDDINGS)
top1, top3 = tasa_top_k(sims_bge, CORRECTAS, 1), tasa_top_k(sims_bge, CORRECTAS, 3)
print(f"{MODELO_EMBEDDINGS}: top-1 = {top1:.0%} | top-3 = {top3:.0%}\n")
for i, (fila, c) in enumerate(zip(sims_bge, CORRECTAS)):
    puesto = posicion_correcta(fila, c)
    if puesto > 1:
        orden = np.argsort(-fila)
        print(f"✘ «{PREGUNTAS[i]}»")
        print(f"    eligió   ({fila[orden[0]]:.3f}): {FRASES[orden[0]]}")
        print(f"    2.ª opc. ({fila[orden[1]]:.3f}): {FRASES[orden[1]]}")
        print(f"    correcta ({fila[c]:.3f}, puesto {puesto}): {FRASES[c]}")
print("\nLee los fallos con lo aprendido en la lección 5: la negación ('no tienen cafeína') atrae frases")
print("con 'bebida'; y cuando la pregunta no comparte el vocabulario de la respuesta ('cafetera' vs")
print("'servicio técnico'), gana una frase con vocabulario vagamente cercano ('bebida', 'turno').")

# %% [markdown]
# ## 4. Comparar modelos con la misma vara (opcional)
#
# Ahora sí podemos comparar modelos **sin adivinar**. Tres preguntas que el README responde y aquí medimos:
#
# 1. **¿Más dimensiones = mejor búsqueda?** `all-minilm` (384), `nomic-embed-text` (768), `bge-m3` (1024)
#    y `qwen3-embedding:4b` (2560).
# 2. **¿Importan los prefijos de nomic?** `search_query: ` / `search_document: ` frente a nada.
# 3. **¿Y si le pongo prefijos a bge-m3**, que no los necesita?
#
# Cada modelo se carga en memoria la primera vez, así que esta celda puede tardar un poco.

# %%
candidatos = [
    ("all-minilm", 384, "", ""),
    ("nomic-embed-text", 768, "", ""),
    ("nomic-embed-text", 768, "search_query: ", "search_document: "),
    (MODELO_EMBEDDINGS, 1024, "", ""),
    (MODELO_EMBEDDINGS, 1024, "search_query: ", "search_document: "),
    ("qwen3-embedding:4b", 2560, "", ""),
]
resultados = []
for modelo, dims, pq, pd in candidatos:
    if not any(n.split(":")[0] == modelo.split(":")[0] for n in instalados):
        print(f"(me salto {modelo}: no está instalado; `ollama pull {modelo}` si quieres probarlo)")
        continue
    inicio = time.perf_counter()
    try:
        sims = sims_bge if (modelo == MODELO_EMBEDDINGS and not pq) else matriz_similitudes(modelo, pq, pd)
    except Exception as error:  # p. ej., sin memoria para un modelo grande
        print(f"(no pude usar {modelo}: {error})")
        continue
    etiqueta = modelo + (" + prefijos" if pq else "")
    resultados.append((etiqueta, dims, tasa_top_k(sims, CORRECTAS, 1), tasa_top_k(sims, CORRECTAS, 3),
                       time.perf_counter() - inicio))

print(f"\n{'modelo':32s} {'dims':>5s} {'top-1':>6s} {'top-3':>6s} {'segundos':>9s}")
for etiqueta, dims, t1, t3, seg in resultados:
    print(f"{etiqueta:32s} {dims:5d} {t1:6.0%} {t3:6.0%} {seg:9.1f}")

if resultados:
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(resultados))
    ax.bar(x - 0.2, [r[2] * 100 for r in resultados], width=0.4, label="top-1")
    ax.bar(x + 0.2, [r[3] * 100 for r in resultados], width=0.4, label="top-3")
    ax.set_xticks(x, [f"{r[0]}\n({r[1]} dims)" for r in resultados], fontsize=7)
    ax.set_ylabel("% de preguntas acertadas")
    ax.set_ylim(0, 105)
    ax.set_title("Mini evaluación: misma vara para todos los modelos")
    ax.legend()
    plt.savefig(DIR_SALIDAS / "n2_06_mini_evaluacion.png", dpi=110, bbox_inches="tight")
    plt.show()

# %% [markdown]
# **Cómo leer la tabla** (con 15 preguntas, cada pregunta vale ~7 puntos: diferencias de 1 pregunta
# pueden ser azar):
#
# - Los modelos pensados para inglés (`all-minilm`, `nomic-embed-text`) fallan mucho en español,
#   y la pregunta en inglés tampoco les ayuda a encontrar la respuesta en español.
# - `qwen3-embedding:4b` tiene 2,5 veces más dimensiones y unas 7 veces más parámetros que `bge-m3`...
#   y en este set **no** acierta más. La **dimensión** es el ancho del modelo, no una nota de calidad:
#   lo que decide es **con qué datos y para qué tarea se entrenó**.
# - A nomic los prefijos le ayudan algo en top-3; a bge-m3, que no los espera, no le aportan.
#   Olvidar los prefijos no da error: solo te deja con un modelo peor de lo que podría ser.
#
# En el nivel 5 formalizarás esta idea como *hit@k* y la aplicarás a todo el sistema RAG.
#
# ## 🧪 Experimenta
#
# 1. Agrega 3 preguntas propias (por ejemplo, en portugués) con su frase correcta y vuelve a medir.
# 2. Quita las distractoras "trampa" (E-12, E-34, el latte) y mira cuánto sube el top-1. ¿Era un test justo?
# 3. Cambia el prefijo de nomic por el de E5 (`"query: "` / `"passage: "`). ¿Qué pasa?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué mide el top-3 que no mide el top-1?
# 2. ¿Por qué no basta con mirar un ejemplo para decidir qué modelo es mejor?
# 3. Si un modelo de 2560 dimensiones acierta igual que uno de 1024, ¿cuál elegirías para un notebook de 8 GB?
#
# <details><summary>Respuestas</summary>
#
# 1. Si la respuesta correcta está "cerca de ganar": en un RAG se le pasan varios trozos al LLM, así que estar entre los 3 primeros ya es útil.
# 2. Porque un ejemplo puede salir bien o mal por suerte; con un set de preguntas obtienes un porcentaje comparable entre modelos.
# 3. El de 1024: misma calidad medida, menos memoria por vector y un modelo mucho más liviano y rápido.
#
# </details>
