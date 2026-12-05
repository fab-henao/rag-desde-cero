# %% [markdown]
# # 🔎 Lección 10 (opcional) · Recuperación avanzada: cinco técnicas por dentro
#
# **Lección de profundización: no hace falta para el examen principal.** Cada parte es independiente:
#
# 1. **Preguntas de dos saltos:** una búsqueda o descomponer la pregunta con el LLM.
# 2. **Autoconsulta (*self-query*):** el LLM convierte la pregunta en un **filtro** de Qdrant.
# 3. **Recuperación contextual** (Anthropic, 2024) frente al encabezado fijo del nivel 4.
# 4. **Multivector y MaxSim:** un vector por frase en vez de uno por trozo.
# 5. **Caché del prefijo del prompt:** por qué el orden del prompt cambia la velocidad.
#
# **Tiempo estimado:** 60 minutos. **Necesitas:** Ollama (`bge-m3`, `gemma3:4b`; `llama3.1:8b` es
# opcional para la parte 2) y Qdrant. Hace unas 70 llamadas al LLM.

# %%
import json
import re
import sys
import time

import numpy as np
from qdrant_client.models import (Distance, FieldCondition, Filter, MatchValue, MultiVectorComparator,
                                  MultiVectorConfig, PointStruct, VectorParams)

from comun import cargar_documentos, embed, modelos_instalados, trocear_documentos
from comun.config import ARCHIVO_EVALUACION, DIR_NIVELES, MODELO_LLM

try:
    instalados = set(modelos_instalados())
except Exception:
    print("❌ No puedo conectar con Ollama. Ábrelo y vuelve a correr la lección.")
    sys.exit(1)
HAY_LLM = MODELO_LLM in instalados or f"{MODELO_LLM}:latest" in instalados
HAY_LLAMA = "llama3.1:8b" in instalados
try:
    from comun.base_vectorial import _id_estable, buscar, cliente_qdrant, indexar

    qc = cliente_qdrant()
    qc.get_collections()
except Exception:
    print("❌ No puedo conectar con Qdrant (docker compose up -d).")
    sys.exit(1)
if not HAY_LLM:
    print(f"⚠️ Falta {MODELO_LLM}: esta lección lo necesita en casi todas las partes. Instálalo con: ollama pull {MODELO_LLM}")
    sys.exit(0)

from comun.llm import cliente_ollama

docs = cargar_documentos()
trozos = trocear_documentos(docs, tamano=600, solapamiento=100)
COLECCION = "n5_c600"
indexar(trozos, coleccion=COLECCION, recrear=True)
print(f"✅ Listo ({len(trozos)} trozos). llama3.1:8b {'disponible' if HAY_LLAMA else 'no instalado (la parte 2 usará ' + MODELO_LLM + ')'}.")


def llm_json(prompt: str, esquema: dict, modelo: str = MODELO_LLM) -> dict:
    r = cliente_ollama.chat(model=modelo, messages=[{"role": "user", "content": prompt}], format=esquema,
                            options={"temperature": 0})
    return json.loads(r.message.content)


# %% [markdown]
# ## Parte 1 · Preguntas de dos saltos (*multi-hop*)
#
# Algunas preguntas necesitan **dos** datos que viven en trozos distintos: "¿Cuánto cuesta un latte con
# leche de avena?" = precio del latte (cafés clásicos) + recargo de la avena (leches vegetales). Una sola
# búsqueda tiende a traer muy bien **uno** de los dos.
#
# **Descomponer:** el LLM separa la pregunta en sub-preguntas, buscamos cada una (k=2) y juntamos.
# Medimos la **cobertura**: cuántos de los dos datos necesarios llegaron al contexto.

# %%
dos_saltos = [
    ("¿Cuánto cuesta un latte con leche de avena?", [("menu.md", "Latte | $3.000"), ("menu.md", "$400 adicionales")]),
    ("Si la máquina muestra E-34, ¿a qué empresa llamo y qué código de cliente doy?",
     [("maquina_vesta_3000.md", "Presión de bomba"), ("maquina_vesta_3000.md", "NB-2207")]),
    ("¿Cuánto me cuesta un Café Aurora si llevo mi propio termo?", [("menu.md", "$3.900"), ("sostenibilidad.md", "$200")]),
    ("¿Cuántas órbitas acumulo si compro un Sándwich Saturno?", [("menu.md", "$5.400"), ("preguntas_frecuentes.md", "Por cada $1.000")]),
    ("¿En qué ciudad está la tostaduría y qué locales usan paneles solares?",
     [("sostenibilidad.md", "Quilpué"), ("sostenibilidad.md", "paneles solares")]),
    ("¿Quién diseñó el logo y de qué color son los delantales del uniforme?",
     [("historia.md", "Camila Soto"), ("politicas_empleados.md", "3 delantales")]),
]
ESQUEMA_SUB = {"type": "object", "properties": {"subpreguntas": {"type": "array", "items": {"type": "string"}}},
               "required": ["subpreguntas"]}


def cobertura(contexto: list[dict], piezas) -> int:
    return sum(any(t["fuente"] == f and pista in t["texto"] for t in contexto) for f, pista in piezas)


tot_unica = tot_desc = busquedas_desc = 0
print(f"{'pregunta':<62}{'única k=4':>10}{'descompuesta':>14}")
for pregunta, piezas in dos_saltos:
    unica = buscar(pregunta, k=4, coleccion=COLECCION)
    subs = llm_json(f"Divide la pregunta en las sub-preguntas simples necesarias para responderla (2 o 3). "
                    f"Devuelve JSON con la lista 'subpreguntas'.\n\nPregunta: {pregunta}", ESQUEMA_SUB)["subpreguntas"][:3]
    vistos, contexto = set(), []
    for s in subs:
        for t in buscar(s, k=2, coleccion=COLECCION):
            if t["id"] not in vistos:
                vistos.add(t["id"])
                contexto.append(t)
    busquedas_desc += len(subs)
    c_u, c_d = cobertura(unica, piezas), cobertura(contexto, piezas)
    tot_unica, tot_desc = tot_unica + c_u, tot_desc + c_d
    print(f"{pregunta[:60]:<62}{c_u:>8}/2{c_d:>12}/2   sub: {subs}")
n = len(dos_saltos)
print(f"\nCobertura total: única {tot_unica}/{2 * n} · descompuesta {tot_desc}/{2 * n}")
print(f"Costo por pregunta: única = 0 llamadas al LLM y 1 búsqueda · descompuesta = 1 llamada y {busquedas_desc / n:.1f} búsquedas")

# %% [markdown]
# En esta máquina las dos quedaron empatadas (11 de 12 datos), pero fallaron en preguntas **distintas**: la
# única no trajo el descuento del termo; la descompuesta perdió el código NB-2207 porque partió la pregunta
# en 3 sub-preguntas encadenadas ("una vez que sepa la empresa...") que buscan mal por separado. Y mira las
# sub-preguntas del Sándwich Saturno: "¿Cuántas órbitas tiene Saturno?". El LLM confundió el planeta con el
# sándwich; aquí no costó nada porque la búsqueda igual trajo los trozos, pero es un aviso: **la
# descomposición es otro paso que puede equivocarse** y hay que revisarlo.
#
# Si la búsqueda única ya trae los dos datos (pasa cuando ambos están en el mismo trozo o en trozos muy
# parecidos), descomponer solo agrega una llamada. Cuando están en documentos distintos (Café Aurora +
# descuento del termo), descomponer suele cubrir mejor. Ojo con el número de trozos: la descompuesta manda
# hasta 6 trozos al LLM, la única 4; compáralas también con la única a k=6 (🧪 Experimenta).

# %% [markdown]
# ## Parte 2 · Autoconsulta: de pregunta a filtro
#
# En el nivel 3 filtraste por payload (`fuente`). La **autoconsulta** hace que el LLM **extraiga** el filtro
# de la pregunta. Enriquecemos el payload con `tipo` (qué clase de documento) y `anios` (años que menciona
# el trozo) en una colección nueva, `n5_autoconsulta`.
#
# ```
# "¿Qué pasó en 2023 según la historia?"  ──LLM──►  {"tipo": "historia", "anio": 2023}
#                                                        │ validar (esquema JSON + valores permitidos)
#                                                        ▼
#                              Filter(must=[tipo == "historia", anios == 2023]) + búsqueda vectorial
#   ¿0 resultados? → plan B: quitar el año → plan C: quitar también el tipo
# ```

# %%
TIPOS = {"menu.md": "menu", "maquina_vesta_3000.md": "manual_tecnico", "politicas_empleados.md": "politicas",
         "preguntas_frecuentes.md": "preguntas_frecuentes", "historia.md": "historia", "sostenibilidad.md": "sostenibilidad"}
AUTO = "n5_autoconsulta"
vectores = embed([t["texto"] for t in trozos])
if qc.collection_exists(AUTO):
    qc.delete_collection(AUTO)
qc.create_collection(AUTO, vectors_config=VectorParams(size=vectores.shape[1], distance=Distance.COSINE))
qc.upsert(AUTO, points=[
    PointStruct(id=_id_estable(t), vector=v.tolist(),
                payload={**t, "tipo": TIPOS[t["fuente"]], "anios": sorted({int(a) for a in re.findall(r"\b(20[12]\d)\b", t["texto"])})})
    for t, v in zip(trozos, vectores)])
ESQUEMA_FILTRO = {"type": "object", "properties": {
    "tipo": {"type": ["string", "null"], "enum": list(TIPOS.values()) + [None]},
    "anio": {"type": ["integer", "null"]}}, "required": ["tipo", "anio"]}
MODELO_AUTO = "llama3.1:8b" if HAY_LLAMA else MODELO_LLM


def extraer_filtro(pregunta: str) -> dict:
    datos = llm_json(f"""Extrae un filtro de búsqueda de la pregunta. Tipos de documento posibles: {', '.join(TIPOS.values())}.
"tipo": el tipo de documento si la pregunta lo deja claro, si no null. "anio": el año (número) si la pregunta menciona uno, si no null.
Devuelve JSON con "tipo" y "anio".

Pregunta: {pregunta}""", ESQUEMA_FILTRO, modelo=MODELO_AUTO)
    tipo = datos.get("tipo") if datos.get("tipo") in TIPOS.values() else None  # validación: solo valores conocidos
    anio = datos.get("anio") if isinstance(datos.get("anio"), int) and 2000 <= datos["anio"] <= 2100 else None
    return {"tipo": tipo, "anio": anio}


def buscar_autoconsulta(pregunta: str, k: int = 3):
    filtro = extraer_filtro(pregunta)
    v = embed(pregunta)[0].tolist()
    intentos = [("filtro completo", filtro), ("plan B: sin año", {**filtro, "anio": None}), ("plan C: sin filtro", {"tipo": None, "anio": None})]
    for nombre, f in intentos:
        condiciones = []
        if f["tipo"]:
            condiciones.append(FieldCondition(key="tipo", match=MatchValue(value=f["tipo"])))
        if f["anio"]:
            condiciones.append(FieldCondition(key="anios", match=MatchValue(value=f["anio"])))
        puntos = qc.query_points(AUTO, query=v, limit=k, with_payload=True,
                                 query_filter=Filter(must=condiciones) if condiciones else None).points
        if puntos:
            return filtro, nombre, puntos
    return filtro, "sin resultados", []


for pregunta in ["¿Qué pasó en 2023 según la historia de la empresa?", "¿Qué cambió en el menú en 2022?",
                 "¿Qué dice el manual técnico sobre la presión de la bomba?", "¿Desde cuándo no se entregan bombillas plásticas?"]:
    filtro, plan, puntos = buscar_autoconsulta(pregunta)
    print(f"{pregunta}\n   filtro extraído por {MODELO_AUTO}: {filtro} → usado: {plan}")
    for p in puntos[:2]:
        print(f"      {p.score:.3f}  {p.payload['tipo']:<20} años {p.payload['anios']}  {p.payload['seccion']}")

# %% [markdown]
# Puntos clave: (1) **validar** lo que devuelve el LLM (solo tipos que existen, años razonables): un filtro
# inventado devuelve 0 resultados o, peor, resultados equivocados; (2) el **plan B** evita responder
# "no encontré nada" solo porque el LLM fue demasiado específico ("menú en 2022" no existe: el menú es de
# 2026); (3) el filtro se aplica **dentro** de Qdrant, antes de ordenar por similitud.

# %% [markdown]
# ## Parte 3 · Recuperación contextual frente al encabezado fijo
#
# En el nivel 4 cada trozo lleva delante un **encabezado fijo**: "título del documento — sección". En 2024,
# Anthropic propuso la **recuperación contextual** (*Contextual Retrieval*): un LLM lee el **documento
# completo** y escribe 1-2 frases que sitúan cada trozo ("Este fragmento del manual de la Vesta 3000
# describe qué hacer ante los códigos de error..."), y eso se antepone al trozo antes del embedding.
#
# Comparamos tres variantes con las 39 preguntas (19 oficiales + 20 reservadas): sin encabezado,
# encabezado fijo y contexto escrito por el LLM. Y medimos el **costo de ingesta** (40 llamadas al LLM).

# %%
reservadas = json.loads((DIR_NIVELES / "nivel_5_rag_avanzado" / "datos" / "evaluacion_reservada.json").read_text(encoding="utf-8"))["preguntas"]
preguntas39 = [q for q in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"] if not q.get("fuera_de_dominio")] + reservadas
texto_doc = {d["fuente"]: d["texto"] for d in docs}


def cuerpo(t: dict) -> str:
    return t["texto"].split("\n", 1)[1] if "\n" in t["texto"] else t["texto"]  # sin la línea de encabezado


llamadas = tok_entrada = 0
inicio = time.perf_counter()
contextos = []
for t in trozos:
    r = cliente_ollama.chat(model=MODELO_LLM, options={"temperature": 0, "num_predict": 80}, messages=[{"role": "user", "content":
        f"<documento>\n{texto_doc[t['fuente']]}\n</documento>\nEste es un fragmento del documento:\n<fragmento>\n{cuerpo(t)}\n</fragmento>\n"
        "Escribe 1 o 2 frases breves que sitúen el fragmento dentro del documento, para mejorar su búsqueda. Responde solo con esas frases."}])
    contextos.append(r.message.content.strip())
    llamadas += 1
    tok_entrada += r.prompt_eval_count or 0
segundos_ingesta = time.perf_counter() - inicio
print(f"Ejemplo de contexto generado para '{trozos[0]['seccion']}':\n   {contextos[0][:200]}")

variantes = {"sin encabezado": [cuerpo(t) for t in trozos], "encabezado fijo (nivel 4)": [t["texto"] for t in trozos],
             "contextual (LLM)": [f"{c}\n{cuerpo(t)}" for c, t in zip(contextos, trozos)]}


def es_relevante(t: dict, q: dict) -> bool:
    return t["fuente"] == q["fuente"] and q["debe_contener"] in t["texto"]


Vq = embed([q["pregunta"] for q in preguntas39])
print(f"\n{'variante':<28}{'hit@5':>7}{'MRR':>7}")
for nombre, textos in variantes.items():
    Mv = embed(textos)
    hit = rr = 0.0
    for fila, q in zip(Vq @ Mv.T, preguntas39):
        orden = np.argsort(-fila)
        pos = next((i for i, idx in enumerate(orden, start=1) if es_relevante(trozos[idx], q)), None)
        hit += pos is not None and pos <= 5
        rr += 1 / pos if pos else 0
    print(f"{nombre:<28}{hit / len(preguntas39):>7.2f}{rr / len(preguntas39):>7.2f}")
print(f"\nCosto de ingesta contextual: {llamadas} llamadas, {tok_entrada:,} tokens de entrada, {segundos_ingesta:.0f} s"
      f" (el encabezado fijo cuesta 0 llamadas). Cada llamada lee el documento COMPLETO.")

# %% [markdown]
# En esta máquina: sin encabezado MRR ≈ 0.94, encabezado fijo ≈ 0.99, contextual ≈ 0.96, con un costo de
# 40 llamadas y ≈ 26.000 tokens de entrada solo para indexar 6 documentos cortos. Aquí el encabezado fijo,
# gratis, ganó.
#
# Para decidir mira las dos cosas: ¿cuánto sube el MRR? ¿Cuánto cuesta indexar? Con documentos cortos y bien
# titulados como los nuestros, el encabezado fijo ya da casi todo el contexto; la recuperación contextual
# brilla con documentos largos donde un trozo suelto ("la cifra subió un 3 %") no dice de qué habla. Anthropic
# reduce el costo con **caché del prompt** (el documento es el mismo prefijo en todas las llamadas: Parte 5).

# %% [markdown]
# ## Parte 4 · Multivector: un vector por frase y MaxSim
#
# Un trozo de 600 caracteres se resume en **un** vector: si el dato está enterrado en una frase secundaria,
# ese vector "promedio" puede no parecerse a la pregunta. Con **multivector**, cada trozo guarda **varios**
# vectores (aquí, uno por frase) y Qdrant compara con **MaxSim**:
#
# ```
# MaxSim(consulta, trozo) = Σ  max  coseno(q_i, d_j)
#                          q_i  d_j
#   (para cada vector de la consulta, su mejor frase del trozo; luego se suman)
#
# Cuenta pequeña: consulta con 1 vector q; trozo con 3 frases cuyos cosenos con q son 0.30, 0.82, 0.41
#   un solo vector del trozo entero → coseno ≈ "promedio difuso", p. ej. 0.55
#   MaxSim = max(0.30, 0.82, 0.41) = 0.82   → gana la frase que de verdad responde
# Con 2 vectores de consulta (q1, q2) y cosenos q1: [0.30, 0.82, 0.41], q2: [0.60, 0.20, 0.10]
#   MaxSim = 0.82 + 0.60 = 1.42
# ```
#
# Es la idea de **ColBERT** (Khattab y Zaharia, 2020), que usa un vector por **token**; nosotros usamos uno
# por frase para que se vea claro. Probamos con preguntas sobre **detalles enterrados**.

# %%
q1, q2 = np.array([0.30, 0.82, 0.41]), np.array([0.60, 0.20, 0.10])
print(f"Comprobación de la cuenta: MaxSim con q = {q1.max():.2f} · con (q1, q2) = {q1.max() + q2.max():.2f}")

frases_por_trozo = [[f for f in re.split(r"(?<=[.!?:])\s+|\n+", t["texto"]) if len(f.strip()) > 15] or [t["texto"]] for t in trozos]
MULTI = "n5_multi"
if qc.collection_exists(MULTI):
    qc.delete_collection(MULTI)
qc.create_collection(MULTI, vectors_config=VectorParams(size=vectores.shape[1], distance=Distance.COSINE,
                                                         multivector_config=MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM)))
total_vectores = 0
puntos_multi = []
for t, frases in zip(trozos, frases_por_trozo):
    vs = embed(frases)
    total_vectores += len(vs)
    puntos_multi.append(PointStruct(id=_id_estable(t), vector=vs.tolist(), payload=t))
qc.upsert(MULTI, points=puntos_multi)

enterradas = [
    ("¿Cuánto dura cada conexión al wifi?", "máximo de 2 horas"), ("¿Cuántos minutos se guarda una reserva?", "15 minutos"),
    ("¿Cuántos cupos tiene la Noche de Estrellas?", "30 personas"), ("¿Qué lleva el Alfajor Lunar?", "maicena"),
    ("¿Cada cuánto cambia la clave del wifi?", "todos los lunes"), ("¿Qué día se hace el reparto de propinas?", "los lunes"),
    ("¿A qué temperatura sale el agua de la Vesta?", "93 °C"), ("¿Cuántas mesas tenía el primer local?", "cuatro mesas"),
    ("¿Las órbitas vencen?", "12 meses"), ("¿Cuánto cuesta el jarabe de vainilla?", "$500"),
]


def mrr_en(coleccion: str, multivector: bool) -> tuple[float, float]:
    hit1 = rr = 0.0
    for pregunta, pista in enterradas:
        v = embed(pregunta)[0].tolist()
        puntos = qc.query_points(coleccion, query=[v] if multivector else v, limit=10, with_payload=True).points
        pos = next((i for i, p in enumerate(puntos, start=1) if pista in p.payload["texto"]), None)
        hit1 += pos == 1
        rr += 1 / pos if pos else 0
    return hit1 / len(enterradas), rr / len(enterradas)


h_u, m_u = mrr_en(COLECCION, False)
h_m, m_m = mrr_en(MULTI, True)
print(f"{'':<26}{'vectores':>9}{'memoria (float32)':>19}{'hit@1':>7}{'MRR':>7}")
print(f"{'un vector por trozo':<26}{len(trozos):>9}{len(trozos) * 1024 * 4 / 1024:>16.0f} KB{h_u:>7.2f}{m_u:>7.2f}")
print(f"{'un vector por frase':<26}{total_vectores:>9}{total_vectores * 1024 * 4 / 1024:>16.0f} KB{h_m:>7.2f}{m_m:>7.2f}")
print(f"El multivector ocupa {total_vectores / len(trozos):.1f} veces más memoria.")

# %% [markdown]
# En esta máquina: hit@1 0.70 → 0.90 y MRR 0.85 → 0.95 con 178 vectores en vez de 40 (≈ 4.5 veces la memoria).
# El multivector gana precisión con detalles enterrados a cambio de **multiplicar la memoria** (y el
# cálculo de MaxSim es más caro que un coseno). En producción se combina: búsqueda rápida con un vector
# por trozo y re-ordenamiento con multivector sobre los candidatos (como el reranking de la lección 3).

# %% [markdown]
# ## Parte 5 · Caché del prefijo: el orden del prompt importa
#
# Cuando Ollama procesa un prompt, guarda el estado interno de los tokens ya leídos (la *caché KV*). Si la
# siguiente llamada **empieza igual**, puede reutilizar ese trabajo y procesar solo lo nuevo. En un RAG, el
# prefijo largo (instrucciones + contexto) puede repetirse entre preguntas sobre los mismos documentos.
#
# Diseño del experimento: bloques de 5 llamadas con el **mismo contexto largo** (≈ 2.600 tokens) y
# **distinta pregunta**: un bloque con la pregunta **al final** (prefijo idéntico) y otro **al principio**
# (el prompt cambia casi desde el primer token). Repetimos los dos bloques 2 veces y miramos la mediana de
# `prompt_eval_duration` (tiempo en procesar el prompt) de las llamadas 2 a 5 de cada bloque (la 1.ª de cada
# bloque nunca puede aprovechar la caché). También mostramos `prompt_eval_count` (tokens del prompt).

# %%
import statistics

from comun.rag import formatear_contexto

contexto_largo = formatear_contexto(buscar("¿Cuánto cuesta el Café Aurora?", k=25, coleccion=COLECCION))
preguntas_cache = ["¿Cuánto cuesta el Café Aurora?", "¿Qué lleva el Eclipse?", "¿Cuánto cuesta el Agujero Negro?",
                   "¿Hay leche de avena?", "¿Qué es el Kuchen de murta?"]
cliente_ollama.chat(model=MODELO_LLM, messages=[{"role": "user", "content": "hola"}], options={"num_predict": 1})  # calentar
medianas = {"al final": [], "al principio": []}
for repeticion in range(2):
    for orden in medianas:
        tiempos = []
        for p in preguntas_cache:
            contenido = f"CONTEXTO:\n{contexto_largo}\n\nPREGUNTA: {p}" if orden == "al final" else f"PREGUNTA: {p}\n\nCONTEXTO:\n{contexto_largo}"
            r = cliente_ollama.chat(model=MODELO_LLM, messages=[{"role": "user", "content": contenido}],
                                    options={"temperature": 0, "num_predict": 5})
            tiempos.append(r.prompt_eval_duration / 1e6)
        medianas[orden].append(statistics.median(tiempos[1:]))
        print(f"repetición {repeticion + 1} · pregunta {orden:<13} prompt_eval_count {r.prompt_eval_count} · "
              f"ms por llamada: {[round(t) for t in tiempos]}")
fin, ini = statistics.mean(medianas["al final"]), statistics.mean(medianas["al principio"])
print(f"\nMediana (llamadas 2-5): pregunta al final {fin:.0f} ms · pregunta al principio {ini:.0f} ms")
if fin < 0.7 * ini:
    print("→ Se ve la caché del prefijo: con el prefijo idéntico, el prompt se procesa mucho más rápido.")
else:
    print("→ En esta corrida no se ve una diferencia clara (ver la explicación de abajo).")

# %% [markdown]
# Cómo interpretar lo que salga:
# - `prompt_eval_count` informa **el total** de tokens del prompt en las dos variantes (≈ 2.650): no te dice
#   cuántos salieron de la caché. El **tiempo** es el que delata la reutilización.
# - En la máquina donde se escribió la lección, en algunas corridas se vio con claridad (pregunta al final:
#   ≈ 80-110 ms desde la 2.ª llamada; pregunta al principio: ≈ 700 ms en todas) y en otras las dos variantes
#   salieron rápidas. ¿Por qué? Ollama guarda **varias** cachés a la vez (una por "ranura" de peticiones en
#   paralelo), las versiones recientes pueden reutilizar trozos del prompt aunque no estén al principio, y
#   otros procesos que usan la GPU a la vez meten mucho ruido. Por eso repetimos y miramos medianas.
# - La regla práctica no depende de esos detalles: **lo fijo primero (instrucciones, documentos), lo variable
#   al final (la pregunta)**. Es lo que permite reutilizar la caché, y los proveedores de API cobran más
#   barato los tokens que salen de ella.

# %%
for c in [AUTO, MULTI]:
    if qc.collection_exists(c):
        qc.delete_collection(c)
print("Colecciones de esta lección borradas.")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Parte 1: compara la descompuesta con la búsqueda única a **k=6** (mismo número de trozos). ¿Sigue ganando?
# 2. Parte 2: escribe una pregunta con un año que no existe en ningún trozo ("¿qué pasó en 2020?"). ¿Qué plan se usa?
# 3. Parte 4: cambia la división en frases por una división en ventanas de 100 caracteres. ¿Mejora o empeora?
# 4. Parte 5: pon 6 preguntas seguidas con la pregunta al final y otra petición "ajena" en medio. ¿Se mantiene la caché?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué una pregunta de dos saltos puede fallar con una sola búsqueda?
# 2. ¿Para qué sirve el plan B en la autoconsulta?
# 3. ¿Por qué conviene poner la pregunta al final del prompt?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque necesita dos datos de trozos distintos, y el vector de la pregunta completa se parece más a
#    uno de ellos; el otro puede quedar fuera del top-k.
# 2. Para no quedarse sin resultados cuando el filtro extraído es demasiado específico o equivocado: se
#    relaja el filtro paso a paso en vez de responder "no encontré nada".
# 3. Porque así el prefijo largo (instrucciones + contexto) es idéntico entre llamadas y se reutiliza la
#    caché: solo se procesan los tokens nuevos de la pregunta, lo que baja la latencia (y el costo en APIs).
#
# </details>
