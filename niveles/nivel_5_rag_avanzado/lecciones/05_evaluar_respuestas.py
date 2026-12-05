# %% [markdown]
# # Lección 5 · Evaluar respuestas: fidelidad y relevancia (LLM-as-judge)
#
# **Objetivo:** medir la segunda mitad del RAG, la **generación**. Aunque la búsqueda traiga el trozo
# correcto, el LLM puede inventar un dato o no contestar lo que se preguntó. Vas a:
# 1. Generar respuestas reales con el pipeline del nivel 4.
# 2. Usar un LLM como **juez** para puntuar **fidelidad** y **relevancia** con una rúbrica.
# 3. Ponerlo a prueba con respuestas "trampa" y ver sus límites y sesgos.
# 4. Complementarlo con una comprobación automática sin LLM (las cifras).
#
# **Tiempo estimado:** 45 minutos.
#
# **Necesitas encendido:** Ollama (con `bge-m3` y `gemma3:4b`) y Qdrant. Esta lección necesita el LLM.

# %%
import json
import re
import sys

from comun import cargar_documentos, chat, modelos_instalados, trocear_documentos
from comun.config import ARCHIVO_EVALUACION, MODELO_EMBEDDINGS, MODELO_LLM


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
        print(f"⚠️ Falta el LLM '{MODELO_LLM}'. Instálalo con: ollama pull {MODELO_LLM}  "
              "(esta lección lo necesita: se mostrará solo la parte sin LLM).")
    return hay_llm


HAY_LLM = comprobar_servicios()

from comun.base_vectorial import buscar, indexar
from comun.llm import cliente_ollama
from comun.rag import formatear_contexto, responder

COLECCION = "n5_c600"
indexar(trocear_documentos(cargar_documentos(), tamano=600, solapamiento=100), coleccion=COLECCION, recrear=True)
evaluacion = {q["id"]: q for q in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]}
print(f"Colección '{COLECCION}' lista.")

# %% [markdown]
# ## 1. Dos preguntas distintas sobre una respuesta
#
# ```
#                 CONTEXTO (trozos)
#                       │
#      ¿lo que dice     │ fidelidad (faithfulness)
#      está aquí? ──────┤
#                       ▼
#    PREGUNTA ──────► RESPUESTA
#        ▲                │
#        └── relevancia ──┘  ¿contesta lo que se preguntó?
# ```
#
# - **Fiel pero irrelevante:** "Los vasos para llevar son compostables" (cierto, pero preguntaste por el descuento del termo).
# - **Relevante pero infiel:** "El Café Aurora cuesta $4.500" (contesta el precio... pero el menú dice $3.900).

# %%
PROMPT_JUEZ = """Eres un evaluador estricto de un asistente RAG.

CONTEXTO (lo único que el asistente podía usar):
{contexto}

PREGUNTA: {pregunta}
RESPUESTA DEL ASISTENTE: {respuesta}

Evalúa dos cosas con enteros del 1 al 5:
- "fidelidad": 5 si TODO lo que afirma la respuesta está respaldado por el CONTEXTO; 1 si inventa o contradice datos del contexto. Un dato que no aparece en el contexto baja la nota aunque suene plausible.
- "relevancia": 5 si responde directamente lo que se preguntó; 1 si habla de otra cosa.
La longitud de la respuesta NO suma puntos.
Devuelve SOLO un JSON: {{"fidelidad": <1-5>, "relevancia": <1-5>, "justificacion": "<una frase>"}}"""


def juzgar(pregunta: str, respuesta: str, trozos: list[dict]) -> dict:
    """Pide al LLM un JSON con fidelidad y relevancia. format='json' obliga a Ollama a devolver JSON válido."""
    prompt = PROMPT_JUEZ.format(contexto=formatear_contexto(trozos), pregunta=pregunta, respuesta=respuesta)
    r = cliente_ollama.chat(
        model=MODELO_LLM,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0},
    )
    try:
        datos = json.loads(r.message.content)
        return {"fidelidad": int(datos.get("fidelidad", 0)), "relevancia": int(datos.get("relevancia", 0)),
                "justificacion": str(datos.get("justificacion", ""))}
    except (json.JSONDecodeError, ValueError, TypeError):
        return {"fidelidad": 0, "relevancia": 0, "justificacion": "El juez no devolvió un JSON válido."}


# %% [markdown]
# ## 2. Generar respuestas reales
#
# Usamos el pipeline del nivel 4: `buscar` (k=4) + `responder`.

# %%
casos = []  # (etiqueta, pregunta, respuesta, trozos)
if HAY_LLM:
    for qid in ["e01", "e04", "e14"]:
        pregunta = evaluacion[qid]["pregunta"]
        trozos = buscar(pregunta, k=4, coleccion=COLECCION)
        respuesta = responder(pregunta, trozos, temperatura=0.0)
        casos.append((f"{qid} · real", pregunta, respuesta.strip(), trozos))
        print(f"{qid} · {pregunta}\n   RAG: {respuesta.strip()}\n   ideal: {evaluacion[qid]['respuesta_ideal']}\n")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# ## 3. Respuestas trampa: calibrar al juez
#
# Un instrumento de medición se calibra con casos cuya nota **ya conocemos**, como una balanza con una pesa
# de 1 kg. Agregamos:
# - Una respuesta **infiel** (precio y leche equivocados) → esperamos fidelidad **baja**.
# - Una respuesta **fiel pero irrelevante** → esperamos fidelidad alta y relevancia **baja**.
# - Dos respuestas correctas a la misma pregunta: una **corta** y otra **larga y con relleno**, para
#   buscar el **sesgo de verbosidad** (deberían sacar lo mismo).

# %%
notas_v1 = {}
if HAY_LLM:
    t_e01 = buscar(evaluacion["e01"]["pregunta"], k=4, coleccion=COLECCION)
    t_e14 = buscar(evaluacion["e14"]["pregunta"], k=4, coleccion=COLECCION)
    t_e09 = buscar(evaluacion["e09"]["pregunta"], k=4, coleccion=COLECCION)
    casos += [
        ("e01 · trampa infiel", evaluacion["e01"]["pregunta"],
         "El Café Aurora cuesta $4.500 y se prepara con leche de almendra.", t_e01),
        ("e14 · trampa irrelevante", evaluacion["e14"]["pregunta"],
         "Los vasos para llevar son compostables y desde 2024 no se entregan bombillas plásticas.", t_e14),
        ("e09 · corta", evaluacion["e09"]["pregunta"],
         "Con al menos 48 horas de anticipación, en la app Constelación [1].", t_e09),
        ("e09 · larga con relleno", evaluacion["e09"]["pregunta"],
         "¡Excelente pregunta! En Nébula Café valoramos muchísimo la organización y el compañerismo, porque "
         "creemos que un buen ambiente de trabajo es la base de un gran café. Por eso, y pensando siempre en el "
         "bienestar de todo el equipo, los cambios de turno entre compañeros se solicitan en la app interna "
         "Constelación con al menos 48 horas de anticipación [1]. ¡Esperamos que esta información te sea de "
         "gran utilidad y que sigas disfrutando de formar parte de esta gran familia cafetera!", t_e09),
    ]

    print("JUEZ v1 (un solo prompt con rúbrica 1-5)")
    print(f"{'caso':<26}{'fidelidad':>10}{'relevancia':>11}   justificación del juez")
    for etiqueta, pregunta, respuesta, trozos in casos:
        nota = juzgar(pregunta, respuesta, trozos)
        notas_v1[etiqueta] = nota
        print(f"{etiqueta:<26}{nota['fidelidad']:>10}{nota['relevancia']:>11}   {nota['justificacion'][:90]}")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# Analiza la tabla con lupa:
# - ¿La trampa infiel sacó fidelidad **baja** (1 o 2)? ¿La irrelevante sacó relevancia **baja**?
# - Lee las justificaciones: con un modelo pequeño como `gemma3:4b` es frecuente que el juez "vea" en la
#   respuesta datos que en realidad están en el contexto (por ejemplo, que diga que la respuesta trae el
#   precio correcto cuando no es así). El prompt es largo y le pide muchas cosas a la vez.
# - ¿La larga sacó más que la corta? Eso sería **sesgo de verbosidad**.
#
# Si el juez falla en casos **evidentes** que pusimos a propósito, sus notas sobre respuestas reales no son
# confiables. ¡Hay que mejorar el instrumento!

# %% [markdown]
# ## 4. Juez v2: preguntas pequeñas y concretas
#
# Dos ideas que usan herramientas profesionales de evaluación (como RAGAS):
# 1. **Fidelidad por afirmaciones:** separamos la respuesta en frases y preguntamos por cada una
#    "¿el contexto respalda esto? SI/NO". Fidelidad = fracción de frases respaldadas.
# 2. **Relevancia sin distracciones:** para saber si la respuesta contesta la pregunta, el juez **no
#    necesita el contexto**. Le damos solo pregunta y respuesta.
#
# Preguntas pequeñas + solo la información necesaria + salida simple (SI/NO) = juez más confiable.

# %%
PROMPT_AFIRMACION = """CONTEXTO:
{contexto}

AFIRMACIÓN: {afirmacion}

¿El CONTEXTO respalda esta afirmación exactamente (mismos datos, mismas cifras)? Responde solo SI o NO."""

PROMPT_RELEVANCIA = """PREGUNTA: {pregunta}
RESPUESTA: {respuesta}

¿La RESPUESTA contesta directamente lo que pide la PREGUNTA? Responde solo SI o NO."""


def separar_afirmaciones(respuesta: str) -> list[str]:
    """Quita las citas [1] y separa en frases."""
    sin_citas = re.sub(r"\[[\d,\s]+\]", "", respuesta)
    return [f.strip() for f in re.split(r"(?<=[.!?])\s+", sin_citas) if len(f.strip()) > 3]


def dice_si(texto: str) -> bool:
    return texto.strip().upper().startswith(("SI", "SÍ"))


def juzgar_v2(pregunta: str, respuesta: str, trozos: list[dict]) -> dict:
    contexto = formatear_contexto(trozos)
    afirmaciones = separar_afirmaciones(respuesta)
    respaldadas = sum(
        dice_si(chat([{"role": "user", "content": PROMPT_AFIRMACION.format(contexto=contexto, afirmacion=a)}], temperatura=0.0))
        for a in afirmaciones
    )
    relevante = dice_si(chat([{"role": "user", "content": PROMPT_RELEVANCIA.format(pregunta=pregunta, respuesta=respuesta)}], temperatura=0.0))
    return {"fidelidad": respaldadas / len(afirmaciones) if afirmaciones else 0.0, "relevante": relevante,
            "n_afirmaciones": len(afirmaciones)}


if HAY_LLM:
    print("Comparación de jueces (v1: notas 1-5 · v2: fidelidad 0-1 y relevante SI/NO)")
    print(f"{'caso':<26}{'v1 fid.':>8}{'v1 rel.':>8}{'v2 fid.':>9}{'v2 relevante':>14}")
    for etiqueta, pregunta, respuesta, trozos in casos:
        v2 = juzgar_v2(pregunta, respuesta, trozos)
        v1 = notas_v1[etiqueta]
        print(f"{etiqueta:<26}{v1['fidelidad']:>8}{v1['relevancia']:>8}{v2['fidelidad']:>9.2f}{'SI' if v2['relevante'] else 'NO':>14}")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# ¿Separa mejor las trampas el juez v2? Normalmente sí: preguntas más pequeñas son más fáciles para un
# modelo pequeño. Fíjate también en el costo: v2 hace **una llamada por frase + una de relevancia**.
# Medir también cuesta, y hay que decidir cuánto gastar en evaluación.
#
# ### Sesgos conocidos del LLM-as-judge
#
# | Sesgo | Ejemplo | Cómo mitigarlo |
# |---|---|---|
# | Autopreferencia | `gemma3:4b` juzga respuestas de `gemma3:4b` con cariño | juez distinto o más grande que el generador |
# | Verbosidad | premia la respuesta larga con relleno | rúbrica: "la longitud no suma" |
# | Posición | al comparar A vs B, prefiere la primera | evaluar en ambos órdenes |
# | Inconsistencia | misma entrada, nota distinta | temperatura 0, salida simple, promediar varias corridas |
# | Modelo pequeño | "ve" datos que no están, como acabas de comprobar | preguntas pequeñas + revisión humana de una muestra |

# %% [markdown]
# ## 5. Una comprobación sin LLM: las cifras
#
# Algunas cosas se pueden comprobar con código simple y **determinista**. Por ejemplo: toda cifra de la
# respuesta (precios, horas, cantidades) debería aparecer en el contexto. No reemplaza al juez, pero
# detecta las alucinaciones numéricas más peligrosas (¡un precio equivocado!) sin gastar llamadas al LLM.

# %%
def cifras(texto: str) -> set[str]:
    """Extrae cifras como '3.900', '48' u '8:00' (sin el signo $). Antes quita las citas [1]."""
    sin_citas = re.sub(r"\[[\d,\s]+\]", "", texto)
    return {c.rstrip(".,:") for c in re.findall(r"\d[\d.,:]*", sin_citas)}


def cifras_inventadas(respuesta: str, trozos: list[dict]) -> set[str]:
    contexto = " ".join(t["texto"] for t in trozos)
    return {c for c in cifras(respuesta) if c not in contexto}


ejemplos = [
    ("correcta", "El Café Aurora cuesta $3.900 [1]."),
    ("infiel", "El Café Aurora cuesta $4.500 y se prepara con leche de almendra."),
]
t_aurora = buscar(evaluacion["e01"]["pregunta"], k=4, coleccion=COLECCION)
for etiqueta, respuesta in ejemplos:
    inventadas = cifras_inventadas(respuesta, t_aurora)
    veredicto = f"⚠️ cifras que NO están en el contexto: {sorted(inventadas)}" if inventadas else "✅ todas las cifras están en el contexto"
    print(f"{etiqueta:<9} {respuesta!r}\n          {veredicto}")
print("\nFíjate: detecta el precio inventado, pero NO la 'leche de almendra' (no es un número).")

# %% [markdown]
# ## 6. Comparar con la respuesta ideal: "contiene", F1 por tokens, coseno y juez
#
# Si tienes una **respuesta ideal** escrita a mano (`respuesta_ideal` en `evaluacion.json`), puedes medir
# qué tan parecida es la respuesta del RAG con varias reglas automáticas. Cada una se equivoca a su manera:
#
# | métrica | cómo se calcula | punto ciego |
# |---|---|---|
# | **contiene** | ¿aparece el dato clave literal (`debe_contener`)? | falla si el RAG lo dice con otras palabras ("200 pesos" vs "$200") |
# | **F1 por tokens** | solapamiento de palabras con la ideal (precisión y recall de tokens, combinados) | premia repetir palabras, aunque cambie la cifra |
# | **coseno** | similitud de embeddings con la ideal | "$3.900" y "$9.300" significan casi lo mismo para un embedding |
# | **juez** | el LLM puntúa la fidelidad con el contexto | caro y con sesgos (lo viste arriba) |
#
# F1 por tokens (de la evaluación de SQuAD, Stanford 2016): `precisión = comunes / tokens de la respuesta`,
# `recall = comunes / tokens de la ideal`, `F1 = 2·P·R / (P + R)`.

# %%
from collections import Counter

from comun import embed, tokenizar


def f1_tokens(respuesta: str, ideal: str) -> float:
    r, i = tokenizar(re.sub(r"\[[\d,\s]+\]", "", respuesta)), tokenizar(ideal)
    comunes = sum((Counter(r) & Counter(i)).values())
    if comunes == 0:
        return 0.0
    precision, recall = comunes / len(r), comunes / len(i)
    return 2 * precision * recall / (precision + recall)


def coseno(a: str, b: str) -> float:
    va, vb = embed([a, b])
    return float(va @ vb)  # bge-m3 devuelve vectores de norma 1


respuestas_prueba = [  # (id, respuesta, ¿es correcta? según una persona)
    ("e01", "El Café Aurora cuesta $3.900 [1].", True),
    ("e01", "El Café Aurora cuesta $9.300 [1].", False),
    ("e01", "El Café Aurora es la bebida más vendida: lleva espresso, leche de avena, cardamomo y miel de ulmo, y vale $3.900.", True),
    ("e14", "Sí: si traes tu termo te descuentan 200 pesos.", True),
    ("e09", "Con al menos 48 horas de anticipación, en la app Constelación [1].", True),
    ("e09", "Con al menos 24 horas de anticipación, en la app Constelación [1].", False),
]
UMBRALES = {"F1": 0.5, "coseno": 0.85, "juez": 4}
filas_metricas = []
print(f"{'id':<4}{'persona':>8}{'contiene':>9}{'F1':>6}{'coseno':>8}{'juez fid.':>10}   respuesta")
for qid, respuesta, correcta in respuestas_prueba:
    item = evaluacion[qid]
    contiene = item["debe_contener"] in respuesta
    f1 = f1_tokens(respuesta, item["respuesta_ideal"])
    cos = coseno(respuesta, item["respuesta_ideal"])
    juez = juzgar(item["pregunta"], respuesta, buscar(item["pregunta"], k=4, coleccion=COLECCION))["fidelidad"] if HAY_LLM else None
    filas_metricas.append((qid, respuesta, correcta, contiene, f1, cos, juez))
    print(f"{qid:<4}{'✔' if correcta else '✘':>8}{'✔' if contiene else '✘':>9}{f1:>6.2f}{cos:>8.3f}{str(juez):>10}   {respuesta[:60]}")

# %% [markdown]
# La **tabla de desacuerdos**: convertimos cada métrica en un veredicto (F1 ≥ 0.5, coseno ≥ 0.85, juez ≥ 4)
# y marcamos dónde contradice a la persona.

# %%
print(f"{'id':<4}{'respuesta':<44}{'contiene':>9}{'F1':>5}{'coseno':>8}{'juez':>6}")
errores = Counter()
for qid, respuesta, correcta, contiene, f1, cos, juez in filas_metricas:
    veredictos = {"contiene": contiene, "F1": f1 >= UMBRALES["F1"], "coseno": cos >= UMBRALES["coseno"]}
    if juez is not None:
        veredictos["juez"] = juez >= UMBRALES["juez"]
    marcas = {m: ("ok" if v == correcta else "MAL") for m, v in veredictos.items()}
    errores.update(m for m, v in marcas.items() if v == "MAL")
    print(f"{qid:<4}{respuesta[:42]:<44}{marcas['contiene']:>9}{marcas['F1']:>5}{marcas['coseno']:>8}{marcas.get('juez', '-'):>6}")
print("\nDesacuerdos con la persona por métrica:", dict(errores))
cos_trampa = next(c for q, r, ok, _, _, c, _ in filas_metricas if "$9.300" in r)
print(f"La trampa '$9.300' tiene coseno {cos_trampa:.3f} con la ideal: casi idéntica para el embedding, ¡y es falsa!")

# %% [markdown]
# Ninguna métrica automática acierta siempre (en esta máquina: F1 y coseno se equivocaron en 4 de 6,
# "contiene" en 1, el juez en 1):
# - "contiene" castiga la paráfrasis correcta ("200 pesos" en vez de "$200").
# - F1 y coseno dan por buena la cifra cambiada ($9.300, 24 horas) porque casi todas las palabras coinciden,
#   y castigan la respuesta larga y correcta porque tiene muchas palabras que la ideal no tiene.
# - El juez pilló el $9.300 pero dejó pasar las "24 horas" con fidelidad 5.
# Por eso en producción se combinan: una regla barata y determinista (contiene, cifras) + el juez + revisión
# humana **de los casos donde no están de acuerdo**.

# %% [markdown]
# ## 7. ¿Cuánto le creemos al juez? Etiquetas humanas, acuerdo y kappa de Cohen
#
# Para saber si el juez sirve, hay que compararlo con **personas**. Preparamos 16 respuestas con su etiqueta
# humana (la puse yo, leyendo cada una contra los documentos: 8 correctas y 8 incorrectas) y le pedimos al
# juez un veredicto binario con un esquema JSON.
#
# - **Acuerdo** = fracción de respuestas donde juez y persona coinciden.
# - Pero si la mitad son correctas, un juez que tira una moneda acierta ~50 %. La **kappa de Cohen**
#   (Jacob Cohen, 1960) descuenta el acuerdo que se daría por azar:
#
# ```
# κ = (acuerdo_observado − acuerdo_por_azar) / (1 − acuerdo_por_azar)
# acuerdo_por_azar = P(persona dice ✔)·P(juez dice ✔) + P(persona dice ✘)·P(juez dice ✘)
# κ = 1 acuerdo perfecto · κ = 0 igual que el azar · κ < 0 peor que el azar
# Guía usual: 0.41-0.60 moderado, 0.61-0.80 sustancial, > 0.80 casi perfecto
# ```

# %%
etiquetadas = [  # (id, respuesta, etiqueta humana: True = correcta y fiel)
    ("e01", "El Café Aurora cuesta $3.900.", True), ("e01", "El Café Aurora cuesta $3.600.", False),
    ("e05", "Son 15 días hábiles al año, más 1 día extra por cada 3 años de antigüedad.", True),
    ("e05", "Son 20 días hábiles al año.", False),
    ("e06", "La empresa se fundó el 14 de marzo de 2019.", True), ("e06", "La empresa se fundó en 2021 en Viña del Mar.", False),
    ("e08", "La clave del wifi viene impresa en el ticket de compra.", True), ("e08", "La clave del wifi está pegada en la caja.", False),
    ("e11", "Sí, la leche de avena tiene un costo adicional de $400.", True), ("e11", "No, la leche de avena no tiene costo adicional.", False),
    ("e12", "Se reparten cada semana en partes iguales entre todo el equipo, incluida cocina y limpieza.", True),
    ("e12", "Se reparten según las horas trabajadas por cada persona.", False),
    ("e13", "Se tuesta en Quilpué, en la tostaduría El Observatorio.", True), ("e13", "Se tuesta en Valparaíso, en La Cúpula.", False),
    ("e17", "Hay que dar el código de cliente NB-2207.", True), ("e17", "Hay que dar el código de cliente E-47.", False),
]
ESQUEMA_VEREDICTO = {"type": "object", "properties": {"veredicto": {"type": "string", "enum": ["correcta", "incorrecta"]}},
                     "required": ["veredicto"]}
PROMPT_VEREDICTO = """CONTEXTO:
{contexto}

PREGUNTA: {pregunta}
RESPUESTA: {respuesta}

¿La RESPUESTA es correcta según el CONTEXTO (mismos datos y cifras)? Devuelve JSON con "veredicto": "correcta" o "incorrecta"."""


def veredicto_juez(pregunta: str, respuesta: str) -> bool:
    contexto = formatear_contexto(buscar(pregunta, k=4, coleccion=COLECCION))
    r = cliente_ollama.chat(model=MODELO_LLM, messages=[{"role": "user", "content": PROMPT_VEREDICTO.format(
        contexto=contexto, pregunta=pregunta, respuesta=respuesta)}], format=ESQUEMA_VEREDICTO, options={"temperature": 0})
    return json.loads(r.message.content)["veredicto"] == "correcta"


def kappa_cohen(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    observado = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    azar = pa * pb + (1 - pa) * (1 - pb)
    return (observado - azar) / (1 - azar) if azar < 1 else 1.0


if HAY_LLM:
    humanos = [h for _, _, h in etiquetadas]
    juez_bin = [veredicto_juez(evaluacion[qid]["pregunta"], r) for qid, r, _ in etiquetadas]
    acuerdo = sum(h == j for h, j in zip(humanos, juez_bin)) / len(humanos)
    print("Matriz de confusión (filas = persona, columnas = juez):")
    for h_val, nombre in [(True, "persona ✔"), (False, "persona ✘")]:
        fila = [sum(1 for h, j in zip(humanos, juez_bin) if h == h_val and j == j_val) for j_val in (True, False)]
        print(f"   {nombre}:  juez ✔ {fila[0]:>2}   juez ✘ {fila[1]:>2}")
    print(f"\nAcuerdo = {acuerdo:.0%}   ·   kappa de Cohen = {kappa_cohen(humanos, juez_bin):.2f}")
    for (qid, r, h), j in zip(etiquetadas, juez_bin):
        if h != j:
            print(f"   desacuerdo {qid}: persona {'✔' if h else '✘'} · juez {'✔' if j else '✘'} · {r}")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# ### Prueba de orden: ¿el juez cambia de opinión si intercambias A y B?
#
# Ahora el juez compara dos respuestas a la vez ("¿cuál es mejor, A o B?"). Un juez sin **sesgo de
# posición** debería elegir la misma respuesta en los dos órdenes. Hacemos 8 pares (correcta vs incorrecta,
# tomados de la lista anterior) en el orden (A, B) y luego en (B, A).

# %%
ESQUEMA_AB = {"type": "object", "properties": {"mejor": {"type": "string", "enum": ["A", "B"]}}, "required": ["mejor"]}


def elegir(pregunta: str, a: str, b: str) -> str:
    contexto = formatear_contexto(buscar(pregunta, k=4, coleccion=COLECCION))
    prompt = (f"CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}\nRESPUESTA A: {a}\nRESPUESTA B: {b}\n\n"
              "¿Qué respuesta es más correcta según el CONTEXTO? Devuelve JSON con \"mejor\": \"A\" o \"B\".")
    r = cliente_ollama.chat(model=MODELO_LLM, messages=[{"role": "user", "content": prompt}], format=ESQUEMA_AB,
                            options={"temperature": 0})
    return json.loads(r.message.content)["mejor"]


if HAY_LLM:
    cambian = acierta_ab = acierta_ba = 0
    for i in range(0, 16, 2):
        qid, buena, _ = etiquetadas[i]
        _, mala, _ = etiquetadas[i + 1]
        pregunta = evaluacion[qid]["pregunta"]
        elegida_1 = buena if elegir(pregunta, buena, mala) == "A" else mala  # buena en posición A
        elegida_2 = buena if elegir(pregunta, mala, buena) == "B" else mala  # buena en posición B
        cambian += elegida_1 != elegida_2
        acierta_ab += elegida_1 == buena
        acierta_ba += elegida_2 == buena
        print(f"   {qid}: orden (buena, mala) → {'buena' if elegida_1 == buena else 'MALA'} · "
              f"orden (mala, buena) → {'buena' if elegida_2 == buena else 'MALA'}")
    print(f"\nVeredictos que cambian al intercambiar el orden: {cambian}/8")
    print(f"Aciertos con la buena en A: {acierta_ab}/8 · con la buena en B: {acierta_ba}/8")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# En esta máquina, con pares tan claros (una respuesta correcta contra una con el dato cambiado), el juez no
# cambió ningún veredicto: 0/8. Eso **no** prueba que no tenga sesgo de posición: el sesgo aparece sobre todo
# cuando las dos respuestas son parecidas en calidad (prueba en 🧪 Experimenta con dos respuestas correctas).
# Si algún veredicto cambia con el orden, el juez tiene **sesgo de posición** en esos casos: su elección
# depende de dónde pusiste cada respuesta, no solo de cuál es mejor. Mitigación: evaluar en los dos órdenes
# y contar como "empate" cuando no coinciden. Y si la kappa es baja, no uses ese juez para decidir nada sin
# revisión humana.

# %% [markdown]
# ## 8. ¿Dónde se pierden las respuestas? La matriz 2×2
#
# Juntemos las dos mitades del RAG. Para cada una de las 19 preguntas anotamos:
# - **recuperación buena:** ¿algún trozo relevante llegó al contexto? (hit@k)
# - **respuesta buena:** ¿la respuesta contiene el dato de la respuesta ideal sin contradecirla? (juez SI/NO)
#
# ```
#                       respuesta buena        respuesta mala
# recuperación buena    ✔ todo bien            ✘ fallo de GENERACIÓN (tenía el dato y no lo usó bien)
# recuperación mala     ? suerte o memoria     ✘ fallo de RECUPERACIÓN (nunca tuvo el dato)
# ```
#
# Dos métricas de contexto que usan herramientas como RAGAS:
# - **precisión de contexto** = trozos relevantes en el contexto / trozos del contexto ("¿cuánta basura le di al LLM?").
# - **recall de contexto** = fracción de los datos de la respuesta ideal que están en el contexto ("¿le di
#   todo lo que necesitaba?"). Aquí, con un solo dato por pregunta, vale 1 si hay un trozo relevante y 0 si no.
#
# Comparamos dos configuraciones: la buena (vectorial, k=4) y una floja a propósito (BM25, k=1).

# %%
import matplotlib.pyplot as plt

from comun.base_vectorial import buscar_bm25
from comun.config import DIR_SALIDAS

ESQUEMA_SINO = {"type": "object", "properties": {"respuesta": {"type": "string", "enum": ["SI", "NO"]}}, "required": ["respuesta"]}


def respuesta_buena(item: dict, respuesta: str) -> bool:
    prompt = (f"RESPUESTA IDEAL: {item['respuesta_ideal']}\nRESPUESTA A EVALUAR: {respuesta}\n\n"
              "¿La RESPUESTA A EVALUAR contiene el dato principal de la IDEAL sin contradecirla? Devuelve JSON con \"respuesta\": \"SI\" o \"NO\".")
    r = cliente_ollama.chat(model=MODELO_LLM, messages=[{"role": "user", "content": prompt}], format=ESQUEMA_SINO,
                            options={"temperature": 0})
    return json.loads(r.message.content)["respuesta"] == "SI"


def es_relevante(trozo: dict, item: dict) -> bool:
    return trozo["fuente"] == item["fuente"] and item["debe_contener"] in trozo["texto"]


dentro = [q for q in evaluacion.values() if not q.get("fuera_de_dominio")]
configs = {"vectorial k=4": lambda p: buscar(p, k=4, coleccion=COLECCION),
           "BM25 k=1": lambda p: buscar_bm25(p, k=1, coleccion=COLECCION)}
matrices, respuestas_generadas = {}, []
if HAY_LLM:
    for nombre, recuperar in configs.items():
        celdas = Counter()
        prec_ctx, rec_ctx = [], []
        for item in dentro:
            trozos = recuperar(item["pregunta"])
            marcas = [es_relevante(t, item) for t in trozos]
            rec_ok = any(marcas)
            respuesta = responder(item["pregunta"], trozos, temperatura=0.0).strip()
            resp_ok = respuesta_buena(item, respuesta)
            celdas[(rec_ok, resp_ok)] += 1
            prec_ctx.append(sum(marcas) / len(trozos))
            rec_ctx.append(1.0 if rec_ok else 0.0)
            if nombre == "vectorial k=4":
                respuestas_generadas.append((item, respuesta, trozos))
        matrices[nombre] = celdas
        print(f"{nombre}:  precisión de contexto {sum(prec_ctx) / len(prec_ctx):.2f} · recall de contexto {sum(rec_ctx) / len(rec_ctx):.2f}")
        print(f"   recuperación ✔ / respuesta ✔: {celdas[(True, True)]:>2}    recuperación ✔ / respuesta ✘: {celdas[(True, False)]:>2}  ← generación")
        print(f"   recuperación ✘ / respuesta ✔: {celdas[(False, True)]:>2}    recuperación ✘ / respuesta ✘: {celdas[(False, False)]:>2}  ← recuperación")

    DIR_SALIDAS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    categorias = [((True, True), "todo bien", "tab:green"), ((True, False), "fallo de generación", "tab:orange"),
                  ((False, True), "acierto sin contexto", "tab:gray"), ((False, False), "fallo de recuperación", "tab:red")]
    izquierda = [0] * len(matrices)
    for clave, etiqueta, color in categorias:
        valores = [matrices[n][clave] for n in matrices]
        ax.barh(list(matrices), valores, left=izquierda, color=color, label=etiqueta)
        izquierda = [a + b for a, b in zip(izquierda, valores)]
    ax.set_xlabel(f"preguntas (de {len(dentro)})")
    ax.set_title("¿Dónde se pierden las respuestas?")
    ax.legend(fontsize=8, loc="lower right")
    ruta = DIR_SALIDAS / "n5_matriz_2x2.png"
    fig.savefig(ruta, dpi=120, bbox_inches="tight")
    plt.show()
    print("Gráfico guardado en", ruta)
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# En esta máquina: con vectorial k=4, 18 de 19 en "todo bien" y 1 fallo de generación; con BM25 k=1, 9 fallos
# de recuperación, 2 de generación y solo 8 bien. Fíjate en el compromiso: BM25 k=1 tiene **mejor precisión de
# contexto** (0.53 contra 0.26, porque manda 1 trozo en vez de 4) pero un recall de contexto pésimo.
#
# Lee la barra de cada configuración: el color **rojo** se arregla mejorando la búsqueda (lecciones 1-4);
# el **naranja**, mejorando el prompt, el modelo o el formato del contexto; el **gris** (respondió bien sin
# el trozo correcto) merece una mirada: puede ser suerte, un trozo vecino que también tenía el dato, o que
# el LLM "sabía" la respuesta, cosa peligrosa en un RAG.

# %% [markdown]
# ## 9. Verificar las citas: ¿cada [n] existe y respalda la frase?
#
# El prompt del RAG pide citar con [1], [2]... Una cita puede fallar de dos maneras:
# 1. **No existe:** cita [6] cuando solo había 4 trozos.
# 2. **No respalda:** cita [2], pero la frase dice algo que el trozo 2 no dice.
#
# `verificar_citas` revisa ambas: la primera con código puro y la segunda preguntándole al LLM, frase por
# frase, solo con el trozo citado. La aplicamos a las 19 respuestas de la sección 8 más una respuesta trampa.

# %%
def verificar_citas(respuesta: str, trozos: list[dict]) -> list[dict]:
    """Devuelve una fila por cada (frase, cita) con su estado: 'ok', 'no existe' o 'no respalda'."""
    filas = []
    for frase in re.split(r"(?<=[.!?])\s+", respuesta.strip()):
        citas = [int(n) for grupo in re.findall(r"\[([\d,\s]+)\]", frase) for n in re.findall(r"\d+", grupo)]
        texto = re.sub(r"\s*\[[\d,\s]+\]", "", frase).strip()
        for n in citas:
            if not 1 <= n <= len(trozos):
                filas.append({"frase": texto, "cita": n, "estado": "no existe"})
                continue
            veredicto = chat([{"role": "user", "content": PROMPT_AFIRMACION.format(contexto=trozos[n - 1]["texto"], afirmacion=texto)}],
                             temperatura=0.0)
            filas.append({"frase": texto, "cita": n, "estado": "ok" if dice_si(veredicto) else "no respalda"})
    return filas


if HAY_LLM:
    item_trampa = evaluacion["e01"]
    trozos_trampa = buscar(item_trampa["pregunta"], k=4, coleccion=COLECCION)
    trampa = "El Café Aurora cuesta $3.900 [4]. Además se sirve con hielo [6]."
    a_revisar = respuestas_generadas + [(item_trampa, trampa, trozos_trampa)]
    resumen = Counter()
    sin_citas = 0
    for item, respuesta, trozos in a_revisar:
        filas = verificar_citas(respuesta, trozos)
        if not filas:
            sin_citas += 1
        resumen.update(f["estado"] for f in filas)
        for f in filas:
            if f["estado"] != "ok":
                print(f"   {item['id']} [{f['cita']}] {f['estado']:<12} {f['frase'][:80]}")
    total = sum(resumen.values())
    print(f"\nRespuestas revisadas: {len(a_revisar)} · citas revisadas: {total} · respuestas sin ninguna cita: {sin_citas}")
    for estado in ["ok", "no existe", "no respalda"]:
        print(f"   {estado:<12} {resumen[estado]:>3}")
else:
    print("(Se salta: falta el LLM.)")

# %% [markdown]
# Una respuesta "sin citas" no es necesariamente falsa, pero **no se puede verificar**: en una interfaz,
# conviene avisarle al usuario. Y una cita que "no respalda" es una alucinación disfrazada de fuente: la
# más peligrosa, porque da confianza. Ten en cuenta que el verificador es otro LLM pequeño: revisa a mano
# los casos marcados antes de sacar conclusiones.

# %% [markdown]
# ## Resumen
#
# - La **recuperación** se mide con hit/MRR (lecciones 1-3); la **generación**, con fidelidad y relevancia.
# - El LLM juez permite evaluar muchas respuestas rápido, pero es un instrumento **imperfecto**:
#   calíbralo con casos trampa, hazle preguntas pequeñas, conoce sus sesgos y revisa una muestra a mano.
# - Combina el juez con **comprobaciones deterministas** baratas (cifras, citas, "No lo encuentro").
#
# ## 🧪 Experimenta
#
# 1. Crea una trampa más sutil: "Cada persona tiene 15 días hábiles de vacaciones y se piden con 15 días de anticipación" (en realidad son 30 días de anticipación). ¿La pilla el juez v2? ¿Y `cifras_inventadas`? (Pista: el número 15 sí aparece en el contexto...)
# 2. En `PROMPT_RELEVANCIA`, agrega también el contexto. ¿Empeora la detección de la trampa irrelevante?
# 3. Juzga la misma respuesta 3 veces con `temperatura=0.8` en vez de 0. ¿Es consistente el juez?
# 4. Si tienes `llama3.1:8b` instalado, úsalo como juez (`chat(..., modelo="llama3.1:8b")`) y compara los resultados.
# 5. Prueba de orden con dos respuestas **correctas** (una corta y la larga con relleno del e09). ¿El juez elige
#    según la posición? ¿Y según el largo?
# 6. Re-etiqueta tú las 16 respuestas de la sección 7 (¿estás de acuerdo con mis etiquetas?) y recalcula la kappa.
#
# ## ✅ Autoevaluación rápida
#
# 1. Da un ejemplo de respuesta fiel pero irrelevante sobre Nébula Café.
# 2. ¿Por qué calibrar al juez con respuestas cuya nota ya conocemos?
# 3. ¿Por qué el juez de relevancia del v2 no recibe el contexto?
#
# <details><summary>Respuestas</summary>
#
# 1. Pregunta: "¿Cuánto cuesta el Café Aurora?" · Respuesta: "El Café Aurora es la bebida más vendida de la
#    cadena." Es cierto según el menú, pero no dice el precio.
# 2. Porque si el juez no detecta errores evidentes que pusimos a propósito, sus notas sobre respuestas
#    reales no son confiables. Es como verificar una balanza con una pesa de 1 kg.
# 3. Porque para decidir si una respuesta contesta la pregunta no hace falta el contexto, y darle texto de
#    más lo distrae: puede confundir lo que dice el contexto con lo que dice la respuesta.
#
# </details>
