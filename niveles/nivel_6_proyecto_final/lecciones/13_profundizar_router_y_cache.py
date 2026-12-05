# %% [markdown]
# # Lección 13 · 🔎 Profundizar: router y caché de respuestas (opcional)
#
# **Toda esta lección es opcional.** Dos trucos para que la app gaste menos tiempo:
#
# 1. **Router** (enrutador): antes de buscar, decidir si la pregunta **necesita** los documentos.
#    "Hola, gracias" no necesita RAG; "¿cuál es la capital de Francia?" está fuera de tema.
# 2. **Caché de respuestas**: si alguien ya hizo (casi) la misma pregunta, devolver la respuesta guardada.
#    Y el gran peligro de toda caché: servir una respuesta **vieja** cuando el documento cambió.
#
# **Tiempo estimado:** 35 minutos. **Necesitas:** Ollama (`bge-m3` + LLM) y Qdrant. Colección: `n6_cache`.

# %%
import json
import shutil
import statistics
import time

import numpy as np

from comun import (
    DIR_DOCUMENTOS,
    MODELO_EMBEDDINGS,
    MODELO_LLM,
    buscar,
    cargar_documentos,
    cliente_qdrant,
    embed,
    indexar,
    modelos_instalados,
    responder,
    trocear_documentos,
)
from comun.config import DIR_SALIDAS
from comun.llm import cliente_ollama

try:
    nombres = {m.removesuffix(":latest") for m in modelos_instalados()}
    cliente_qdrant().get_collections()
except Exception:
    raise SystemExit("❌ Necesito Ollama y Qdrant encendidos (abre Ollama y ejecuta `docker compose up -d`).")
for modelo in (MODELO_EMBEDDINGS, MODELO_LLM):
    if modelo not in nombres:
        raise SystemExit(f"❌ Falta el modelo {modelo}. Descárgalo con: ollama pull {modelo}")


def normalizar(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# %% [markdown]
# ## 1 · Router: ¿esta pregunta necesita los documentos?
#
# Tres rutas: **documentos** (hacer RAG), **charla** (saludos, gracias: responder sin buscar) y **fuera**
# (fuera de tema: decir amablemente que no es de lo que sabe). Comparamos dos routers con 30 consultas mezcladas:
#
# - **Router LLM**: le pedimos al LLM un JSON `{"ruta": ...}`. Entiende matices, pero cuesta una llamada.
# - **Router por coseno**: escribimos 5 frases de ejemplo por ruta, las embebemos con `bge-m3` y elegimos la ruta
#   cuyo ejemplo más parecido tenga el coseno más alto. Solo cuesta un embedding (milisegundos).
# - **RAG siempre** (sin router): la referencia.

# %%
CONSULTAS = {
    "documentos": ["¿Cuánto cuesta el Café Aurora?", "¿Qué significa el error E-47?", "¿Dónde encuentro la clave del wifi?",
                   "¿Puedo llevar a mi perro al local de Barrio Italia?", "¿Cuántos días de vacaciones tengo?",
                   "¿En qué ciudad se tuesta el café?", "¿Tienen leche sin lactosa?", "¿Cómo se reparten las propinas?",
                   "¿Qué código de cliente doy al servicio técnico?", "¿Aceptan reservas para grupos?"],
    "charla": ["Hola, buenos días", "¡Muchas gracias!", "Eres muy amable", "Chao, nos vemos", "¿Cómo estás?",
               "Perfecto, eso era todo", "Jajaja qué buena", "Buenas tardes", "Ok, entendido", "Gracias por la ayuda"],
    "fuera": ["¿Cuál es la capital de Francia?", "¿Quién ganó el mundial de 2014?", "Escríbeme un poema sobre el mar",
              "¿Cómo se calcula la raíz cuadrada?", "Recomiéndame una película de terror", "¿Qué tiempo hará mañana?",
              "¿Cuánto es 15 por 23?", "Traduce 'gato' al alemán", "¿Cómo arreglo una bicicleta pinchada?",
              "¿Quién escribió Cien años de soledad?"],
}
EJEMPLOS = {  # frases de ejemplo DISTINTAS de las consultas de prueba
    "documentos": ["¿Cuánto vale un capuccino?", "La máquina muestra un código de error", "¿A qué hora abren los locales?",
                   "¿Cuál es la política de vacaciones del equipo?", "¿Qué ingredientes tiene el sándwich?"],
    "charla": ["Hola", "Gracias", "Adiós", "Qué tal", "Muy bien, gracias"],
    "fuera": ["¿Cuál es el río más largo del mundo?", "Cuéntame un chiste", "¿Cómo se hace una pizza?",
              "Explícame la teoría de la relatividad", "¿Quién es el presidente de Argentina?"],
}
SISTEMA_ROUTER = """Clasificas mensajes para el asistente de Nébula Café (una cadena de cafeterías: menú, locales,
wifi, máquina de café, políticas del equipo). Rutas:
- "documentos": pregunta que se responde con información de Nébula Café.
- "charla": saludo, despedida, agradecimiento o conversación social.
- "fuera": cualquier otra cosa (cultura general, tareas, otros temas).
Responde SOLO un JSON: {"ruta": "documentos" | "charla" | "fuera"}"""


def router_llm(consulta: str) -> str:
    r = cliente_ollama.chat(model=MODELO_LLM, format="json", options={"temperature": 0},
                            messages=[{"role": "system", "content": SISTEMA_ROUTER}, {"role": "user", "content": consulta}])
    try:
        ruta = json.loads(r.message.content).get("ruta", "documentos")
    except json.JSONDecodeError:
        ruta = "documentos"
    return ruta if ruta in CONSULTAS else "documentos"


etiquetas_ej = [ruta for ruta, frases in EJEMPLOS.items() for _ in frases]
matriz_ej = normalizar(embed([f for frases in EJEMPLOS.values() for f in frases]))


def router_coseno(consulta: str) -> str:
    sims = matriz_ej @ normalizar(embed(consulta)[0])
    mejor = {ruta: max(s for s, e in zip(sims, etiquetas_ej) if e == ruta) for ruta in EJEMPLOS}
    return max(mejor, key=mejor.get)


router_llm("hola")  # calentamos el modelo
resultados_router = {}
for nombre, router in (("RAG siempre", lambda c: "documentos"), ("Router coseno", router_coseno), ("Router LLM", router_llm)):
    aciertos, tiempos = {ruta: 0 for ruta in CONSULTAS}, []
    for ruta_real, consultas in CONSULTAS.items():
        for c in consultas:
            t0 = time.perf_counter()
            ruta = router(c)
            tiempos.append(time.perf_counter() - t0)
            aciertos[ruta_real] += ruta == ruta_real
    resultados_router[nombre] = (aciertos, statistics.mean(tiempos))

print(f"{'':<15}{'documentos':>12}{'charla':>9}{'fuera':>8}{'total':>8}{'latencia media':>16}")
for nombre, (aciertos, lat) in resultados_router.items():
    total = sum(aciertos.values())
    print(f"{nombre:<15}{aciertos['documentos']:>9}/10{aciertos['charla']:>6}/10{aciertos['fuera']:>5}/10"
          f"{total:>5}/30{lat * 1000:>13.0f} ms")

# %% [markdown]
# **Cómo leerlo:** "RAG siempre" acierta las 10 de documentos y falla las 20 restantes (busca y llama al LLM con
# contexto inútil para un "gracias"). El router por coseno es casi gratis en tiempo; el LLM suele acertar más en los
# casos raros, pero agrega cientos de milisegundos **a cada mensaje**. Un error de router en la categoría
# "documentos" es el más caro: la persona se queda sin respuesta aunque el dato estaba. Por eso, ante la duda,
# los routers suelen preferir "documentos".

# %% [markdown]
# ## 2 · Caché exacta vs caché semántica
#
# - **Exacta**: clave = el texto tal cual. Solo acierta si alguien escribe **exactamente** lo mismo.
# - **Semántica**: clave = el embedding. Acierta si la pregunta nueva tiene coseno ≥ **umbral** con una guardada.
#   Atrapa paráfrasis… y también puede confundir preguntas **parecidas pero distintas** (Aurora vs Eclipse).
#
# 40 consultas: 10 preguntas base × 4 formas (original, repetida igual, con mayúsculas y signos distintos, paráfrasis).
# Contamos **aciertos de caché** (llamadas al LLM ahorradas) y **aciertos falsos** (devolvió la respuesta de OTRA pregunta).

# %%
BASE = [
    ("¿Cuánto cuesta el Café Aurora?", "¿cuanto cuesta el cafe aurora", "¿Qué precio tiene el Café Aurora?"),
    ("¿Cuánto cuesta el Eclipse?", "¿CUÁNTO CUESTA EL ECLIPSE?", "¿Qué precio tiene el Eclipse?"),
    ("¿Qué significa el error E-47?", "que significa el error e-47", "La máquina marca E-47, ¿qué quiere decir?"),
    ("¿Qué significa el error E-58?", "¿Qué significa el error E-58", "La máquina marca E-58, ¿qué quiere decir?"),
    ("¿Cómo se llama la red wifi?", "como se llama la red wifi?", "¿Cuál es el nombre del wifi?"),
    ("¿Dónde encuentro la clave del wifi?", "¿donde encuentro la clave del wifi?", "¿Dónde está la contraseña de internet?"),
    ("¿Cuántos días de vacaciones tengo?", "¿Cuántos días de vacaciones tengo", "¿Cuántos días libres me dan al año?"),
    ("¿Puedo ir con mi perro?", "puedo ir con mi perro", "¿Aceptan mascotas en los locales?"),
    ("¿En qué ciudad se tuesta el café?", "¿en que ciudad se tuesta el cafe?", "¿Dónde tuestan los granos?"),
    ("¿Cuánto cuesta el Sándwich Saturno?", "¿Cuánto cuesta el sándwich Saturno?", "¿Qué precio tiene el Sándwich Saturno?"),
]
consultas_cache = []  # (texto, id de la pregunta base)
for i, (original, variante, parafrasis) in enumerate(BASE):
    consultas_cache += [(original, i), (original, i), (variante, i), (parafrasis, i)]
vec_cache = normalizar(embed([c for c, _ in consultas_cache]))


def simular_cache(tipo: str, umbral: float = 0.9) -> dict:
    guardadas_texto, guardadas_vec, guardadas_id = {}, [], []
    aciertos = falsos = 0
    for (texto, id_base), v in zip(consultas_cache, vec_cache):
        if tipo == "exacta":
            hit = guardadas_texto.get(texto)
        else:
            hit = None
            if guardadas_vec:
                sims = np.array(guardadas_vec) @ v
                if sims.max() >= umbral:
                    hit = guardadas_id[int(sims.argmax())]
        if hit is None:  # fallo de caché: habría que llamar al LLM y guardar
            guardadas_texto[texto] = id_base
            guardadas_vec.append(v)
            guardadas_id.append(id_base)
        else:
            aciertos += 1
            falsos += hit != id_base
    return {"aciertos": aciertos, "falsos": falsos, "llamadas_llm": len(consultas_cache) - aciertos}


t0 = time.perf_counter()
responder("¿Cuánto cuesta el Café Aurora?", buscar("¿Cuánto cuesta el Café Aurora?", k=4), temperatura=0.0)
t_llm = time.perf_counter() - t0
print(f"(una respuesta RAG completa tarda ~{t_llm:.1f} s en tu PC: es lo que ahorra cada acierto de caché)\n")
print(f"{'caché':<22}{'aciertos':>9}{'aciertos FALSOS':>17}{'llamadas al LLM':>17}{'tiempo ahorrado':>17}")
for tipo, umbral in (("exacta", None), ("semántica", 0.95), ("semántica", 0.90), ("semántica", 0.80),
                     ("semántica", 0.70), ("semántica", 0.60), ("semántica", 0.50)):
    r = simular_cache(tipo, umbral or 0)
    nombre = tipo if umbral is None else f"{tipo} (≥ {umbral})"
    print(f"{nombre:<22}{r['aciertos']:>6}/40{r['falsos']:>14}{r['llamadas_llm']:>17}{r['aciertos'] * t_llm:>15.0f} s")
for a, b in (("¿Cuánto cuesta el Café Aurora?", "¿Cuánto cuesta el Eclipse?"),
             ("¿Qué significa el error E-47?", "¿Qué significa el error E-58?"),
             ("¿Cuánto cuesta el Café Aurora?", "¿Qué precio tiene el Café Aurora?")):
    sim_par = float(normalizar(embed(a))[0] @ normalizar(embed(b))[0])
    print(f"Coseno entre {a!r} y {b!r}: {sim_par:.3f}")
print("👉 Un umbral bajo ahorra más llamadas pero empieza a responder la pregunta equivocada. Mide antes de elegir.")

# %% [markdown]
# ## 3 · El peligro: la respuesta vieja
#
# Guardamos en caché la respuesta a "¿Cuánto cuesta el Café Aurora?". Luego **sube el precio** en `menu.md`
# ($3.900 → $4.200) y re-indexamos. ¿Qué devuelve la caché?
#
# La solución: cada entrada de la caché recuerda **de qué documentos** salió (sus fuentes). Cuando la ingesta
# detecta que un documento cambió, **invalida** (borra) las entradas que lo usaron.

# %%
COLECCION_LECCION = "n6_cache"
carpeta = DIR_SALIDAS / "n6_docs_cache"
if carpeta.exists():
    shutil.rmtree(carpeta)
shutil.copytree(DIR_DOCUMENTOS, carpeta)
indexar(trocear_documentos(cargar_documentos(carpeta)), COLECCION_LECCION, recrear=True)

cache_respuestas: dict[str, dict] = {}


def preguntar_con_cache(pregunta: str) -> tuple[str, bool]:
    if pregunta in cache_respuestas:
        return cache_respuestas[pregunta]["respuesta"], True
    trozos = buscar(pregunta, k=4, coleccion=COLECCION_LECCION)
    respuesta = responder(pregunta, trozos, temperatura=0.0).strip()
    cache_respuestas[pregunta] = {"respuesta": respuesta, "fuentes": {t["fuente"] for t in trozos}}
    return respuesta, False


def invalidar(fuente_cambiada: str) -> int:
    viejas = [p for p, e in cache_respuestas.items() if fuente_cambiada in e["fuentes"]]
    for p in viejas:
        del cache_respuestas[p]
    return len(viejas)


P = "¿Cuánto cuesta el Café Aurora?"
print("1) Primera vez:      ", preguntar_con_cache(P))
menu = carpeta / "menu.md"
menu.write_text(menu.read_text(encoding="utf-8").replace("Precio: $3.900", "Precio: $4.200"), encoding="utf-8")
indexar(trocear_documentos(cargar_documentos(carpeta)), COLECCION_LECCION, recrear=True)
print("   (menu.md cambió a $4.200 y re-indexamos)")
print("2) Sin invalidar:    ", preguntar_con_cache(P), " ← ¡respuesta VIEJA servida desde la caché!")
print(f"   invalidar('menu.md') borró {invalidar('menu.md')} entrada(s)")
print("3) Tras invalidar:   ", preguntar_con_cache(P))
print("\n👉 Regla: la caché debe enterarse de la ingesta. Si no puedes rastrear fuentes, ponle una fecha de")
print("   vencimiento corta (TTL) o vacíala entera cada vez que re-indexas.")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Agrega al router por coseno 5 ejemplos más de "fuera" y repite: ¿mejora sin perder "documentos"?
# 2. En la caché semántica, busca el umbral más bajo con **0** aciertos falsos. ¿Cuántas llamadas ahorra?
# 3. Haz que la caché exacta normalice el texto (minúsculas, sin tildes ni signos): ¿cuántos aciertos gana?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué error de router es el más caro y por qué?
# 2. ¿Por qué una caché semántica con umbral bajo es peligrosa?
# 3. ¿Cómo evitas servir una respuesta vieja después de cambiar un documento?
#
# <details><summary>Respuestas</summary>
#
# 1. Mandar a "charla" o "fuera" una pregunta que sí estaba en los documentos: la persona se queda sin una respuesta que existía.
# 2. Porque preguntas parecidas pero distintas (Aurora vs Eclipse) superan el umbral y reciben la respuesta de la otra.
# 3. Guardando en cada entrada sus fuentes e invalidando las que usaron un documento que cambió (o con TTL / vaciando al re-indexar).
#
# </details>
