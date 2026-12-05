# %% [markdown]
# # Lección 4 · Reescritura de consultas, multi-query y HyDE
#
# **Objetivo:** mejorar la **pregunta** antes de buscar. Los usuarios escriben como hablan
# ("q me dan si junto harto puntaje"), y eso puede despistar a la búsqueda. Vas a probar tres técnicas
# que usan el LLM para transformar la consulta, y a **medir** si de verdad ayudan.
#
# **Tiempo estimado:** 45 minutos.
#
# **Necesitas encendido:** Ollama (con `bge-m3` y `gemma3:4b`) y Qdrant.
# Si falta el LLM, la lección muestra solo la búsqueda original y te avisa.
#
# | Técnica | Llamadas extra al LLM | Idea |
# |---|---|---|
# | Reescritura | 1 | pregunta coloquial → consulta clara |
# | Multi-query | 1 (+ 4 búsquedas: la original y 3 variantes) | 3 versiones distintas + la original, se fusionan con RRF |
# | HyDE | 1 | se busca con una respuesta **hipotética** en vez de con la pregunta |

# %%
import re
import sys
import time

from comun import cargar_documentos, chat, embed, modelos_instalados, trocear_documentos
from comun.config import MODELO_EMBEDDINGS, MODELO_LLM


def comprobar_servicios() -> bool:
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
        print(f"⚠️ Falta el LLM '{MODELO_LLM}' (ollama pull {MODELO_LLM}). Se saltarán las técnicas que lo usan.")
    return hay_llm


HAY_LLM = comprobar_servicios()

from comun.base_vectorial import buscar, cliente_qdrant, fusion_rrf, indexar

COLECCION = "n5_c600"
indexar(trocear_documentos(cargar_documentos(), tamano=600, solapamiento=100), coleccion=COLECCION, recrear=True)
print(f"Colección '{COLECCION}' lista.")

# %% [markdown]
# ## 1. Un mini conjunto de preguntas "como habla la gente"
#
# Escribimos 5 preguntas coloquiales con su pista de relevancia (`debe_contener`), igual que en
# `evaluacion.json`. Así podemos medir la posición del trozo correcto con cada técnica.

# %%
coloquiales = [
    {"pregunta": "q me dan si junto harto puntaje", "debe_contener": "50 órbitas"},
    {"pregunta": "cuanto sale el cafe ese con avena y cardamomo", "debe_contener": "$3.900"},
    {"pregunta": "la vesta tira E58 q onda", "debe_contener": "E-58"},
    {"pregunta": "a q hora atienden los del soporte de la cafetera", "debe_contener": "8:00 a 20:00"},
    {"pregunta": "tienen algo pa celiacos", "debe_contener": "gluten"},
]


def posicion(resultados: list[dict], pista: str):
    """Posición (desde 1) del primer trozo que contiene la pista, o None si no está."""
    return next((i for i, t in enumerate(resultados, start=1) if pista in t["texto"]), None)


K = 10  # miramos los 10 primeros para ver cuánto sube o baja el trozo correcto
for item in coloquiales:
    print(f"{item['pregunta']!r:52} → trozo correcto en posición {posicion(buscar(item['pregunta'], k=K, coleccion=COLECCION), item['debe_contener'])}")

# %% [markdown]
# ## 2. Las tres técnicas
#
# Fíjate en las reglas de los prompts: le pedimos que **conserve** códigos y nombres propios y que **no
# agregue** datos. Los modelos pequeños tienden a "decorar" la consulta, y eso puede empeorar la búsqueda.

# %%
PROMPT_REESCRIBIR = """Reescribe la pregunta de un cliente o trabajador de Nébula Café (cadena de cafeterías chilena) como una consulta de búsqueda clara y completa.
Reglas: corrige la ortografía, traduce los modismos chilenos y conserva exactos los códigos y nombres propios que aparezcan en la pregunta. No agregues palabras, códigos ni nombres que no estén en la pregunta.
Responde SOLO con la consulta reescrita.

Pregunta: {pregunta}"""

PROMPT_MULTI = """Genera 3 formas distintas de formular esta pregunta para buscar en los documentos internos de Nébula Café (cadena de cafeterías chilena). Usa sinónimos y palabras distintas. Conserva exactos los códigos y nombres propios de la pregunta. Responde SOLO con las 3 preguntas, una por línea, sin numerar.

Pregunta: {pregunta}"""

PROMPT_HYDE = """Escribe un párrafo breve (2 o 3 frases) que podría aparecer en un documento interno de Nébula Café (cadena de cafeterías chilena) y que responda esta pregunta. Si no conoces los datos, invéntalos de forma plausible. Responde SOLO con el párrafo.

Pregunta: {pregunta}"""


def llm(prompt: str) -> str:
    return chat([{"role": "user", "content": prompt}], temperatura=0.0).strip()


def buscar_reescrita(pregunta: str, k: int) -> tuple[list[dict], str]:
    consulta = llm(PROMPT_REESCRIBIR.format(pregunta=pregunta))
    return buscar(consulta, k=k, coleccion=COLECCION), consulta


def buscar_multi_query(pregunta: str, k: int) -> tuple[list[dict], list[str]]:
    lineas = llm(PROMPT_MULTI.format(pregunta=pregunta)).splitlines()
    variantes = [l.strip("-•*0123456789. ").strip() for l in lineas if l.strip()][:3]
    # Incluimos SIEMPRE la pregunta original: si las variantes se desvían, la original nos protege
    listas = [buscar(c, k=k, coleccion=COLECCION) for c in [pregunta] + variantes]
    return fusion_rrf(listas, k=k), variantes


def buscar_hyde(pregunta: str, k: int) -> tuple[list[dict], str]:
    hipotesis = llm(PROMPT_HYDE.format(pregunta=pregunta))
    vector = embed(hipotesis)[0].tolist()  # buscamos con el vector de la RESPUESTA hipotética
    puntos = cliente_qdrant().query_points(collection_name=COLECCION, query=vector, limit=k, with_payload=True).points
    return [{**p.payload, "score": p.score} for p in puntos], hipotesis


# %% [markdown]
# ## 3. Veamos qué genera el LLM para la primera pregunta
#
# Ojo con HyDE: el párrafo hipotético puede traer **datos inventados** (precios, horarios...). No importa,
# porque **nunca se muestra al usuario**: solo se usa para buscar. Lo que nos interesa es que "suene" como
# un trozo de documento, porque una respuesta se parece más a un trozo que una pregunta.

# %%
if HAY_LLM:
    ejemplo = coloquiales[0]["pregunta"]
    _, reescrita = buscar_reescrita(ejemplo, K)
    _, variantes = buscar_multi_query(ejemplo, K)
    _, hipotesis = buscar_hyde(ejemplo, K)
    print("Original:   ", ejemplo)
    print("Reescrita:  ", reescrita)
    print("Multi-query:")
    for v in variantes:
        print("   -", v)
    print("HyDE:       ", hipotesis)
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# ## 4. La medición: ¿en qué posición queda el trozo correcto?
#
# Unas 15 llamadas al LLM (3 por pregunta). Menor posición = mejor. "✘" = no aparece en los 10 primeros.

# %%
def texto_pos(p) -> str:
    return str(p) if p else "✘"


if HAY_LLM:
    tecnicas = {
        "reescrita": lambda p: buscar_reescrita(p, K)[0],
        "multi-query": lambda p: buscar_multi_query(p, K)[0],
        "HyDE": lambda p: buscar_hyde(p, K)[0],
    }
    rr = {"original": [], **{n: [] for n in tecnicas}}
    tiempos = {n: 0.0 for n in tecnicas}
    print(f"{'pregunta':<50}{'original':>9}{'reescrita':>10}{'multi':>7}{'HyDE':>6}")
    for item in coloquiales:
        pista = item["debe_contener"]
        posiciones = {"original": posicion(buscar(item["pregunta"], k=K, coleccion=COLECCION), pista)}
        for nombre, funcion in tecnicas.items():
            inicio = time.perf_counter()
            posiciones[nombre] = posicion(funcion(item["pregunta"]), pista)
            tiempos[nombre] += time.perf_counter() - inicio
        for nombre, p in posiciones.items():
            rr[nombre].append(1 / p if p else 0)
        print(f"{item['pregunta'][:48]:<50}{texto_pos(posiciones['original']):>9}{texto_pos(posiciones['reescrita']):>10}"
              f"{texto_pos(posiciones['multi-query']):>7}{texto_pos(posiciones['HyDE']):>6}")

    print(f"\n{'técnica':<12}{'MRR':>6}{'tiempo medio por pregunta':>28}")
    print(f"{'original':<12}{sum(rr['original']) / len(coloquiales):>6.2f}{'(solo búsqueda)':>28}")
    for nombre in tecnicas:
        print(f"{nombre:<12}{sum(rr[nombre]) / len(coloquiales):>6.2f}{tiempos[nombre] / len(coloquiales):>26.2f} s")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# ## 5. ¿Qué aprendimos?
#
# Mira tu tabla con ojo crítico (con un modelo pequeño los resultados varían de una pregunta a otra):
# - A veces una técnica **sube** el trozo correcto (HyDE suele ayudar cuando la pregunta es vaga, porque
#   el párrafo hipotético usa el vocabulario de un documento: "programa de fidelidad", "puntos", "canjear").
# - A veces **empeora**: la reescritura puede cambiar el sentido, quitar una palabra clave o agregar cosas
#   que no estaban (revisa si el modelo cambió nombres propios, como el de la empresa).
# - **Multi-query** suele ser la más estable porque incluye la pregunta original en la fusión.
# - Todas cuestan **una llamada extra al LLM antes de buscar**: más latencia para el usuario.
#
# Con `bge-m3` y un corpus pequeño, la búsqueda original ya es fuerte, así que hay poco margen de mejora.
# En corpus grandes, con usuarios que escriben muy distinto a los documentos, estas técnicas brillan más.
# Una vez más: **no se adopta una técnica porque está de moda, se adopta porque mejora la métrica**.

# %% [markdown]
# ## 6. HyDE por tipo de pregunta: vagas, exactas y fuera de dominio
#
# HyDE funciona porque convierte una búsqueda **asimétrica** (pregunta corta ↔ trozo largo) en una casi
# **simétrica** (párrafo ↔ párrafo). Pero el párrafo hipotético trae **datos inventados**, y esos datos
# también tienen embedding. Separemos tres tipos de pregunta:
#
# | tipo | ejemplo | qué esperamos de HyDE |
# |---|---|---|
# | **vaga** | "algo pa no quedarme dormido" | ayuda: aporta el vocabulario del documento |
# | **exacta** | "¿Cuánto cuesta el Polvo de Estrellas?" | riesgo: inventa una cifra o un detalle que arrastra la búsqueda |
# | **fuera de dominio** | "¿Quién ganó el Mundial de 2014?" | daño: el párrafo "suena" a Nébula Café y sube el score |
#
# Son 8 llamadas al LLM.

# %%
grupos = {
    "vaga": [("algo pa no quedarme dormido", "Espresso"), ("y si la maquina se echa a perder", "Técnica Andes"),
             ("q me dan si junto harto puntaje", "50 órbitas")],
    "exacta": [("¿Cuánto cuesta el Polvo de Estrellas?", "$3.700"), ("¿Cuánto fue el capital inicial de la empresa?", "18 millones"),
               ("¿Cuántos asientos tiene el local de Barrio Italia?", "90 asientos")],
    "fuera de dominio": [("¿Quién ganó el Mundial de fútbol de 2014?", None), ("¿Cómo se cambia el aceite de un auto?", None)],
}
UMBRAL = 0.40  # el de la lección 3
hipotesis_por_pregunta = {}
if HAY_LLM:
    print(f"{'tipo':<17}{'pregunta':<52}{'pos. orig':>10}{'pos. HyDE':>10}{'score 1.º orig→HyDE':>22}")
    for tipo, lista in grupos.items():
        for pregunta, pista in lista:
            original = buscar(pregunta, k=K, coleccion=COLECCION)
            con_hyde, hipotesis = buscar_hyde(pregunta, K)
            hipotesis_por_pregunta[pregunta] = (hipotesis, original, con_hyde)
            p_o = texto_pos(posicion(original, pista)) if pista else "-"
            p_h = texto_pos(posicion(con_hyde, pista)) if pista else "-"
            print(f"{tipo:<17}{pregunta[:50]:<52}{p_o:>10}{p_h:>10}{original[0]['score']:>12.3f} → {con_hyde[0]['score']:.3f}")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# Miremos de cerca una pregunta **exacta**: qué inventó el LLM y qué trozo quedó primero.

# %%
if HAY_LLM:
    pregunta = "¿Cuánto cuesta el Polvo de Estrellas?"
    hipotesis, original, con_hyde = hipotesis_por_pregunta[pregunta]
    print("Pregunta:", pregunta)
    print("Párrafo hipotético:", hipotesis[:300])
    print("Cifras inventadas en el párrafo:", re.findall(r"\$?\d[\d.,]*", hipotesis))
    print(f"\n1.º sin HyDE: {original[0]['seccion']}   (¿trae $3.700? {'sí' if '$3.700' in original[0]['texto'] else 'no'})")
    print(f"1.º con HyDE: {con_hyde[0]['seccion']}   (¿trae $3.700? {'sí' if '$3.700' in con_hyde[0]['texto'] else 'no'})")

    print(f"\nPreguntas FUERA de dominio con el umbral {UMBRAL} de la lección 3:")
    for pregunta, _ in grupos["fuera de dominio"]:
        _, original, con_hyde = hipotesis_por_pregunta[pregunta]
        estado = lambda s: "rechaza ✔" if s < UMBRAL else "DEJA PASAR ✘"
        print(f"   {pregunta[:45]:<47} sin HyDE {original[0]['score']:.3f} ({estado(original[0]['score'])})"
              f" · con HyDE {con_hyde[0]['score']:.3f} ({estado(con_hyde[0]['score'])})")

# %% [markdown]
# Lo que muestran los datos (en esta máquina; con temperatura 0 deberías ver algo muy parecido):
# - En las **vagas**, HyDE suele subir el trozo correcto: el párrafo usa palabras como "programa de
#   lealtad", "puntos", "café expreso", que sí están en los documentos.
# - En las **exactas**, el párrafo inventa cifras y detalles ("$8.500 por taza grande", "descuento por
#   compras al por mayor", "350 millones"). Ese texto inventado se parece a **otro** trozo (la tabla de
#   precios de los cafés clásicos, la introducción de la historia) y lo pone primero. La pregunta original
#   ya traía la palabra clave exacta: HyDE la diluyó entre datos falsos. (No es una ley: en "asientos de
#   Barrio Italia" HyDE sí ayudó, porque su párrafo habló de "local" y "asientos" como el trozo de la
#   expansión. Por eso se mide por tipo de pregunta y no con un promedio.)
# - En las **fuera de dominio**, el párrafo inventado habla de Nébula Café ("la alegría en Chile se reflejó
#   en Nébula Café...") y el score sube muy por encima del umbral: **HyDE rompe el detector de "no lo sé"**.
#   Si usas HyDE, aplica el umbral al score de la pregunta **original**, no al del párrafo hipotético.
#
# Regla práctica: HyDE para preguntas vagas o muy cortas; búsqueda directa (o híbrida) para preguntas con
# datos exactos; y el umbral siempre con la pregunta original.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Agrega a `coloquiales` dos preguntas tuyas con faltas de ortografía y modismos (ej. "cuanto e la propina q me toca"). ¿Qué técnica las rescata?
# 2. Quita del `PROMPT_REESCRIBIR` la regla "No agregues palabras...". ¿Empeora la reescritura?
# 3. En `buscar_multi_query`, quita la pregunta original de la fusión (`listas = [buscar(c, ...) for c in variantes]`). ¿Sigue siendo tan estable?
# 4. Combina técnicas: haz HyDE sobre la pregunta **reescrita**. ¿Vale la pena la segunda llamada?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué en HyDE no importa que el párrafo hipotético tenga datos inventados?
# 2. ¿Por qué conviene incluir la pregunta original en multi-query?
# 3. Nombra un costo de estas técnicas que no se ve en el MRR.
#
# <details><summary>Respuestas</summary>
#
# 1. Porque solo se usa su embedding para buscar trozos reales; el usuario nunca lo ve y la respuesta
#    final se genera con los trozos reales recuperados.
# 2. Porque si el LLM genera variantes que se desvían del sentido, la búsqueda con la pregunta original
#    sigue aportando su ranking a la fusión RRF y evita que el resultado empeore mucho.
# 3. La latencia (una llamada extra al LLM antes de buscar) y el costo de cómputo; también el riesgo de que
#    la reescritura cambie el sentido de la pregunta.
#
# </details>
