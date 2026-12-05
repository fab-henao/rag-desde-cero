# %% [markdown]
# # Lección 7 · Evalúa tu RAG con tu propio set de preguntas
#
# **Objetivo:** tener una herramienta para medir tu app con **tus** documentos y **tus** preguntas
# (la usarás en el proyecto final). Reutilizamos la métrica **hit@k** del nivel 5 y comparamos
# configuraciones: semántica vs híbrida, distintos k, y con/sin reformulación.
#
# **Tiempo estimado:** 40 minutos.
#
# **Necesitas encendido:** Ollama (`bge-m3` + LLM) y Qdrant.
#
# Colección: `n6_eval`.
#
# 👉 **Para tu proyecto:** cambia `CARPETA_DOCUMENTOS` y `ARCHIVO_EVAL` en la siguiente celda
# para apuntar a tus documentos y a tu archivo de preguntas.

# %%
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from comun import (
    ARCHIVO_EVALUACION,
    DIR_DOCUMENTOS,
    MODELO_LLM,
    buscar,
    buscar_hibrido,
    chat,
    cliente_qdrant,
    indexar,
    modelos_instalados,
    trocear_documentos,
)
from comun.config import DIR_SALIDAS, RAIZ

sys.path.insert(0, str(RAIZ / "app"))
import logica  # noqa: E402  (app/logica.py: leer archivos md/txt/pdf igual que la app)

# ====== CONFIGURA AQUÍ TU PROYECTO ======
CARPETA_DOCUMENTOS = DIR_DOCUMENTOS     # ej.: Path(r"C:\Users\tu_usuario\Documentos\mi_tema")
ARCHIVO_EVAL = ARCHIVO_EVALUACION       # ej.: RAIZ / "niveles" / "nivel_6_proyecto_final" / "respuestas" / "mi_evaluacion.json"
TAMANO_TROZO = 600
SOLAPAMIENTO = 100
VALORES_K = [1, 3, 5]
COLECCION_EVAL = "n6_eval"
# ========================================

try:
    modelos = modelos_instalados()
    cliente_qdrant().get_collections()
except Exception:
    raise SystemExit("❌ Necesito Ollama y Qdrant encendidos (abre Ollama y ejecuta `docker compose up -d`).")
if not any(m.removesuffix(":latest") == MODELO_LLM for m in modelos):
    raise SystemExit(f"❌ Falta el modelo {MODELO_LLM}. Descárgalo con: ollama pull {MODELO_LLM}")



def cargar_carpeta(carpeta) -> list[dict]:
    """Lee los .md, .txt y .pdf de una carpeta EXACTAMENTE como la app (los PDF pasan a Markdown, una sección por página)."""
    docs = []
    for ruta in sorted(Path(carpeta).iterdir()):
        if ruta.suffix.lower() in logica.EXTENSIONES_PERMITIDAS:
            try:
                docs.append(logica.leer_archivo_subido(ruta.name, ruta.read_bytes()))
            except ValueError as e:  # por ejemplo, un PDF escaneado sin texto
                print("⚠️", e)
    return docs


documentos = cargar_carpeta(CARPETA_DOCUMENTOS)
trozos = trocear_documentos(documentos, tamano=TAMANO_TROZO, solapamiento=SOLAPAMIENTO)
indexar(trozos, COLECCION_EVAL, recrear=True)
print(f"Indexé {len(documentos)} documentos → {len(trozos)} trozos en '{COLECCION_EVAL}'.")

datos = json.loads(Path(ARCHIVO_EVAL).read_text(encoding="utf-8"))
preguntas = datos["preguntas"]
evaluables = [p for p in preguntas if p.get("debe_contener") and not p.get("historial")]
fuera = [p for p in preguntas if p.get("fuera_de_dominio")]
print(f"Preguntas: {len(preguntas)} · evaluables con hit@k: {len(evaluables)} · fuera de dominio: {len(fuera)}")

# %% [markdown]
# ## hit@k en una línea
#
# Para cada pregunta, ¿aparece el fragmento esperado (`debe_contener`) en alguno de los k primeros trozos?
#
# ```
#  hit@k = preguntas con acierto en el top-k / total de preguntas
# ```
#
# Recordatorio del nivel 5: hit@k mide la **búsqueda**, no la respuesta del LLM.
# Si la búsqueda no trae el dato, el mejor prompt del mundo no lo puede arreglar.


# %%
def posicion_acierto(resultados: list[dict], fragmento: str) -> int | None:
    """Posición (1, 2, ...) del primer trozo que contiene el fragmento, o None si no está."""
    for i, t in enumerate(resultados, start=1):
        if fragmento.lower() in t["texto"].lower():
            return i
    return None


def evaluar(buscador, nombre: str) -> dict:
    k_max = max(VALORES_K)
    posiciones = {}
    for p in evaluables:
        posiciones[p["id"]] = posicion_acierto(buscador(p["pregunta"], k_max), p["debe_contener"])
    hits = {k: sum(1 for pos in posiciones.values() if pos and pos <= k) / len(evaluables) for k in VALORES_K}
    print(f"{nombre:<10}" + "".join(f"  hit@{k} = {v:5.0%}" for k, v in hits.items()))
    return {"hits": hits, "posiciones": posiciones}


resultados = {
    "semántica": evaluar(lambda q, k: buscar(q, k=k, coleccion=COLECCION_EVAL), "semántica"),
    "híbrida": evaluar(lambda q, k: buscar_hibrido(q, k=k, coleccion=COLECCION_EVAL), "híbrida"),
}

# %% [markdown]
# ## ¿Qué preguntas fallan?
#
# El número global es útil, pero **lo que enseña es mirar los fallos uno por uno**:
# ¿la pregunta usa palabras distintas a las del documento? ¿el dato quedó partido entre dos trozos?

# %%
for nombre, r in resultados.items():
    fallos = [p for p in evaluables if not r["posiciones"][p["id"]] or r["posiciones"][p["id"]] > 3]
    print(f"\n{nombre}: {len(fallos)} pregunta(s) sin el dato en el top-3")
    for p in fallos:
        pos = r["posiciones"][p["id"]]
        print(f"  - {p['id']} {p['pregunta']!r} → esperado en {p['fuente']} ('{p['debe_contener']}'), "
              f"posición: {pos if pos else f'fuera del top-{max(VALORES_K)}'}")

# %% [markdown]
# ## Preguntas fuera de dominio: ¿se nota en el score?
#
# Comparamos el **mejor score coseno** de las preguntas del tema con el de las preguntas fuera de dominio.
# Si hay una brecha clara, podrías usar un **umbral** para responder "no lo sé" sin llamar al LLM.

# %%
mejores_dentro = [buscar(p["pregunta"], k=1, coleccion=COLECCION_EVAL)[0]["score"] for p in evaluables]
print(f"Mejor score promedio (preguntas del tema): {sum(mejores_dentro) / len(mejores_dentro):.3f}"
      f" · mínimo: {min(mejores_dentro):.3f}")
for p in fuera:
    print(f"Fuera de dominio {p['pregunta']!r}: mejor score {buscar(p['pregunta'], k=1, coleccion=COLECCION_EVAL)[0]['score']:.3f}")

# %% [markdown]
# ## Preguntas de seguimiento: ¿ayuda reformular?
#
# Un set de evaluación de una app de **chat** debería incluir preguntas que dependen del historial.
# En tu archivo puedes agregar un campo `"historial"` a una pregunta (mira la plantilla al final).
# Aquí probamos dos ejemplos con y sin reformulación, mirando en qué posición del top-5 aparece el dato.
#
# Spoiler: reformular **no es magia**. Con Nébula Café, el primer ejemplo mejora muchísimo, pero en el segundo
# la pregunta autónoma suele hablar del "caudalímetro" (lo que se dijo en el historial) y no del
# "servicio técnico" (lo que realmente se pregunta), así que el trozo con "Técnica Andes" puede seguir sin aparecer.
# Mirar estos casos uno por uno es lo que te dirá cómo mejorar el prompt del reformulador.

# %%
SISTEMA_REFORMULAR = """Reescribes preguntas de seguimiento para que se entiendan solas, sin leer la conversación.
Agrega a la pregunta el tema concreto del que se viene hablando en el historial (producto, código, lugar, persona).
Si la pregunta trata de un tema nuevo que no aparece en el historial, devuélvela igual.
NO respondas la pregunta. Devuelve SOLO la pregunta reescrita, en una línea, en español.

Ejemplo:
HISTORIAL:
Usuario: ¿A qué hora abre la biblioteca central?
Asistente: Abre a las 9:00.
PREGUNTA DE SEGUIMIENTO: ¿y los sábados?
PREGUNTA AUTÓNOMA: ¿A qué hora abre la biblioteca central los sábados?"""


def reformular(historial: list[dict], pregunta: str) -> str:
    lineas = "\n".join(f"{'Usuario' if m['role'] == 'user' else 'Asistente'}: {m['content']}" for m in historial[-6:])
    texto = chat([{"role": "system", "content": SISTEMA_REFORMULAR},
                  {"role": "user", "content": f"HISTORIAL:\n{lineas}\n\nPREGUNTA DE SEGUIMIENTO: {pregunta}\n\nPREGUNTA AUTÓNOMA:"}],
                 temperatura=0.0)
    return next((l.strip().strip('"“”*') for l in texto.splitlines() if l.strip()), pregunta)


seguimiento = [p for p in preguntas if p.get("historial")] or [
    {"id": "s1", "historial": [{"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
                               {"role": "assistant", "content": "El Café Aurora cuesta $3.900."}],
     "pregunta": "¿Y qué ingredientes lleva?", "fuente": "menu.md", "debe_contener": "cardamomo"},
    {"id": "s2", "historial": [{"role": "user", "content": "La máquina marca E-47, ¿qué significa?"},
                               {"role": "assistant", "content": "Es un fallo del caudalímetro del grupo 2; hay que llamar al servicio técnico."}],
     "pregunta": "¿Y a quién llamo?", "fuente": "maquina_vesta_3000.md", "debe_contener": "Técnica Andes"},
]
for p in seguimiento:
    sin = posicion_acierto(buscar(p["pregunta"], k=5, coleccion=COLECCION_EVAL), p["debe_contener"])
    autonoma = reformular(p["historial"], p["pregunta"])
    con = posicion_acierto(buscar(autonoma, k=5, coleccion=COLECCION_EVAL), p["debe_contener"])
    print(f"\n{p['id']}: {p['pregunta']!r}")
    print(f"   reformulada: {autonoma!r}")
    print(f"   posición del dato  sin reformular: {sin or 'fuera del top-5'}  ·  reformulando: {con or 'fuera del top-5'}")
    if con and (not sin or con < sin):
        print("   ✅ Reformular ayudó: la pregunta autónoma trae el dato (o lo sube de posición).")
    elif not con:
        print("   ⚠️ Ni reformulando aparece el dato. Compara la pregunta autónoma con el trozo correcto:")
        print("      ¿usa sus palabras? A veces el reformulador arrastra detalles del historial que alejan")
        print("      la búsqueda del trozo que buscas. Es justo el tipo de fallo que tu set debe descubrir.")
    else:
        print("   = Sin diferencia: la pregunta ya traía el dato sola.")

# %% [markdown]
# ## Gráfico para tu informe

# %%
DIR_SALIDAS.mkdir(exist_ok=True)
fig, eje = plt.subplots(figsize=(7, 4))
ancho = 0.38
for i, (nombre, r) in enumerate(resultados.items()):
    xs = [j + (i - 0.5) * ancho for j in range(len(VALORES_K))]
    barras = eje.bar(xs, [r["hits"][k] * 100 for k in VALORES_K], ancho, label=nombre)
    eje.bar_label(barras, fmt="%.0f%%", fontsize=8)
eje.set_xticks(range(len(VALORES_K)), [f"hit@{k}" for k in VALORES_K])
eje.set_ylim(0, 110)
eje.set_ylabel("% de preguntas")
eje.set_title(f"Evaluación de la búsqueda ({len(evaluables)} preguntas)")
eje.legend()
plt.tight_layout()
ruta = DIR_SALIDAS / "n6_evaluacion_hitk.png"
plt.savefig(ruta, dpi=110)
plt.show()
print("Gráfico guardado en", ruta)

# %% [markdown]
# ## Una prueba que te avisa si empeoras (prueba de regresión)
#
# Ya mediste hit@k una vez. Pero tu app va a cambiar: otro modelo, otro troceado, un "arreglito" en el código…
# ¿Cómo sabes que **no rompiste** la búsqueda? Con una **prueba de regresión**: guardas los números de hoy
# (la **línea base**) y una prueba automática exige que mañana no sean peores.
#
# El archivo es `regresion/test_regresion_busqueda.py` (léelo: es corto). Tiene dos pruebas:
#
# ```
#  1) hit@3 actual  >=  hit@3 de la línea base  −  margen (5 puntos)      ← ¿empeoró el resultado?
#  2) vectores de 2 textos fijos ≈ los guardados (tolerancia 0,001)        ← ¿cambió algo por dentro?
# ```
#
# **¿Por qué "≈ con tolerancia" y no "=="?** Los vectores son números con decimales calculados por la GPU.
# Otra versión de Ollama, otro driver o la CPU en vez de la GPU pueden cambiar el sexto decimal sin que nada
# importante haya cambiado. `np.allclose(a, b, atol=0.001)` acepta esas diferencias minúsculas y avisa cuando
# son grandes (un modelo o un prefijo distinto cambian las centésimas o más).
#
# Python no necesita pytest para correrla: cada prueba es una función `test_...` que lanza `AssertionError` si
# falla. Abajo hay un mini-ejecutor de 10 líneas. (Si instalas pytest, `uv run pytest niveles/nivel_6_proyecto_final/regresion -v`
# hace lo mismo.)

# %%
import importlib.util
import os
import time

RUTA_REGRESION = RAIZ / "niveles" / "nivel_6_proyecto_final" / "regresion" / "test_regresion_busqueda.py"
spec = importlib.util.spec_from_file_location("test_regresion_busqueda", RUTA_REGRESION)
regresion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regresion)

ACTUALIZAR_LINEA_BASE = False  # ponlo en True SOLO cuando cambies algo a propósito y quieras aceptar los nuevos números
instalados = {m.removesuffix(":latest") for m in modelos}
perfiles = ["bge-m3"] + (["nomic-embed-text"] if "nomic-embed-text" in instalados else [])
if ACTUALIZAR_LINEA_BASE or not regresion.ARCHIVO_LINEA_BASE.exists():
    base = regresion.guardar_linea_base(perfiles)
    print("Línea base guardada en", regresion.ARCHIVO_LINEA_BASE)
else:
    base = json.loads(regresion.ARCHIVO_LINEA_BASE.read_text(encoding="utf-8"))
    if any(p not in base for p in perfiles):
        base = regresion.guardar_linea_base([p for p in perfiles if p not in base])
for perfil, datos in base.items():
    print(f"Línea base '{perfil}': hit@3 = {datos['hit@3']:.1%} sobre {datos['n']} preguntas")


def correr_pruebas(nombre: str, **entorno) -> bool:
    """Mini-ejecutor: pone las variables de entorno, corre cada test_ y dice PASA o FALLA (con el motivo)."""
    for clave in [k for k in os.environ if k.startswith("N6_REG_")]:
        del os.environ[clave]
    os.environ.update({k: str(v) for k, v in entorno.items()})
    t0 = time.perf_counter()
    todo_bien = True
    print(f"\n▶ {nombre}")
    for funcion in (regresion.test_hit3_no_baja_de_la_linea_base, regresion.test_vectores_de_referencia_iguales_con_tolerancia):
        try:
            funcion()
            print(f"   ✅ PASA  {funcion.__name__}")
        except AssertionError as e:
            todo_bien = False
            print(f"   ❌ FALLA {funcion.__name__}\n           {e}")
    c, actual = regresion._medicion_actual()
    print(f"   (hit@3 medido: {actual['hit@3']:.1%} · {time.perf_counter() - t0:.1f} s)")
    return todo_bien


correr_pruebas("Todo como el día de la línea base")

# %% [markdown]
# ### Ahora la rompemos a propósito
#
# Tres errores reales que pasan en equipos de verdad. Cada uno debería hacer **fallar** la prueba:
#
# 1. **Otro modelo** para las preguntas (alguien cambió `.env`): `qwen3-embedding:4b` recortado a 1024
#    dimensiones, para que encaje y Qdrant no se queje.
# 2. **num_ctx bajo** (64 tokens): Ollama corta los trozos largos antes de calcular su vector.
# 3. **Prefijo olvidado**: `nomic-embed-text` espera `search_document: ` y `search_query: ` delante de cada texto.

# %%
roturas = []
if "qwen3-embedding:4b" in instalados:
    roturas.append(("1. Otro modelo en las preguntas (qwen3 recortado a 1024)",
                    {"N6_REG_MODELO_CONSULTA": "qwen3-embedding:4b", "N6_REG_DIMENSIONES": 1024}))
roturas.append(("2. num_ctx = 64 (trozos cortados)", {"N6_REG_NUM_CTX": 64}))
if "nomic-embed-text" in instalados:
    roturas.append(("3a. nomic-embed-text CON sus prefijos (su propia línea base)", {"N6_REG_PERFIL": "nomic-embed-text"}))
    roturas.append(("3b. nomic-embed-text con los prefijos OLVIDADOS",
                    {"N6_REG_PERFIL": "nomic-embed-text", "N6_REG_SIN_PREFIJOS": 1}))
for nombre, entorno in roturas:
    correr_pruebas(nombre, **entorno)
for clave in [k for k in os.environ if k.startswith("N6_REG_")]:
    del os.environ[clave]

# %% [markdown]
# ### ¿Qué aprendiste mirando los resultados?
#
# - El **modelo equivocado** se nota en las dos pruebas (en mi PC hit@3 cayó de 100 % a 0 %).
# - Con **num_ctx = 64**, hit@3 bajó poco (en mi PC, de 100 % a 94,7 %: una pregunta de 19), pero los vectores de
#   referencia cambiaron mucho más que la tolerancia. Con 19 preguntas **cada pregunta pesa 5,3 puntos**: el margen
#   de 5 puntos significa "no se permite perder ni una".
# - Con el **prefijo olvidado**, hit@3 casi no se movió (en mi PC 63 % → 58 %), pero la prueba de vectores lo
#   detecta al instante. Una métrica agregada puede esconder un cambio que la prueba de vectores ve.
#
# Moraleja: guarda la línea base, corre la prueba antes de cada cambio grande y actualízala **a propósito**
# (con `ACTUALIZAR_LINEA_BASE = True`) solo cuando el cambio sea una mejora que decidiste.

# %% [markdown]
# ## Plantilla para tu set de evaluación
#
# Guardamos una plantilla en `salidas/n6_mi_evaluacion_plantilla.json`. Cópiala a
# `niveles/nivel_6_proyecto_final/respuestas/mi_evaluacion.json`, escribe **10 preguntas sobre tus documentos**
# y apunta `ARCHIVO_EVAL` a ese archivo. Reglas para que sea un buen set:
#
# - `debe_contener` es un fragmento **literal** y corto que aparece en el trozo correcto (cópialo del documento).
# - Mezcla tipos: datos exactos (números, códigos), paráfrasis (palabras distintas a las del documento),
#   seguimiento (con `historial`) y al menos una **fuera de dominio** (`"fuera_de_dominio": true`).
# - No escribas solo preguntas que ya sabes que funcionan: busca las difíciles.

# %%
plantilla = {
    "descripcion": "Mi set de evaluación. 'debe_contener' = fragmento literal del trozo correcto.",
    "preguntas": [
        {"id": "m01", "tipo": "dato exacto", "pregunta": "¿...?", "fuente": "mi_documento.md",
         "debe_contener": "fragmento literal", "respuesta_ideal": "..."},
        {"id": "m02", "tipo": "paráfrasis", "pregunta": "¿...? (con otras palabras)", "fuente": "otro.md",
         "debe_contener": "fragmento literal", "respuesta_ideal": "..."},
        {"id": "m03", "tipo": "seguimiento",
         "historial": [{"role": "user", "content": "pregunta anterior"},
                       {"role": "assistant", "content": "respuesta anterior"}],
         "pregunta": "¿Y ...?", "fuente": "mi_documento.md", "debe_contener": "fragmento literal",
         "respuesta_ideal": "..."},
        {"id": "m10", "tipo": "fuera de dominio", "pregunta": "¿Cuál es la capital de Francia?", "fuente": None,
         "debe_contener": None, "fuera_de_dominio": True, "respuesta_ideal": "No está en los documentos."},
    ],
}
ruta_plantilla = DIR_SALIDAS / "n6_mi_evaluacion_plantilla.json"
ruta_plantilla.write_text(json.dumps(plantilla, ensure_ascii=False, indent=2), encoding="utf-8")
print("Plantilla guardada en", ruta_plantilla)

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Cambia `TAMANO_TROZO` a 300 y luego a 1200. ¿Cómo cambian hit@1 y hit@3? (Anota los números: te sirven para el proyecto.)
# 2. Agrega a `VALORES_K` el valor 10. ¿Llega al 100 %? Si sí, ¿por qué no usar siempre k=10?
# 3. Escribe 3 preguntas "difíciles" sobre Nébula Café (paráfrasis con palabras que no aparecen en los documentos) en un archivo propio y evalúalas.
# 4. Mira el score de la pregunta fuera de dominio: ¿qué umbral elegirías para decir "no lo sé" sin llamar al LLM? ¿Fallaría alguna pregunta del tema?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué mide hit@k y qué NO mide?
# 2. ¿Por qué tu set de evaluación debe incluir preguntas de seguimiento si tu app es un chat?
# 3. Si hit@5 = 100 % pero hit@1 = 60 %, ¿qué harías con k?
#
# <details><summary>Respuestas</summary>
#
# 1. Mide si el trozo con el dato correcto aparece entre los k primeros resultados de la búsqueda. No mide si el LLM redactó bien la respuesta ni si inventó algo.
# 2. Porque en un chat muchas preguntas dependen del historial; si no las evalúas, no sabrás si la reformulación funciona.
# 3. Usar un k mayor que 1 (por ejemplo 3-5) para que el dato entre al contexto, o mejorar el ranking (híbrida, reranking) si quieres usar menos trozos.
#
# </details>
