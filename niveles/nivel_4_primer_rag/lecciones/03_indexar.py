# %% [markdown]
# # Lección 4.3 · Indexar los trozos en Qdrant (con metadatos)
#
# **Objetivo:** convertir todos los documentos de Nébula Café en trozos con
# metadatos, guardarlos en Qdrant y recuperar los más parecidos a una pregunta (top-k).
#
# **Tiempo estimado:** 45 minutos.
#
# **Qué necesitas encendido:** Ollama (con `bge-m3`) y Qdrant en Docker.
#
# En el nivel 3 ya guardaste vectores en Qdrant. Lo nuevo de hoy es la **ingesta
# completa** y los **metadatos**:
#
# ```
#  cargar_documentos ─► trocear_documentos ─► indexar ──────────► Qdrant (n4_nebula)
#   6 archivos            ~40 trozos           embed + upsert      punto = vector + payload
#                                                                  payload = {id, fuente,
#                                                                    seccion, texto}
# ```

# %%
import time
import urllib.request
from collections import Counter

import matplotlib.pyplot as plt

from comun.config import DIR_SALIDAS, OLLAMA_URL, QDRANT_URL

COLECCION = "n4_nebula"  # en este nivel usamos solo colecciones que empiezan por n4_
DIR_SALIDAS.mkdir(exist_ok=True)


def servicio_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3):
            return True
    except Exception:
        return False


if not servicio_ok(f"{OLLAMA_URL}/api/version"):
    raise SystemExit("No encuentro Ollama. Ábrelo (o ejecuta `ollama serve`) y vuelve a intentarlo.")
if not servicio_ok(f"{QDRANT_URL}/readyz"):
    raise SystemExit("No encuentro Qdrant. En la carpeta del curso ejecuta: docker compose up -d")
print("Ollama y Qdrant responden. ¡Vamos!")

# %% [markdown]
# ## 1. De documentos a trozos con metadatos
#
# Usamos lo que construiste en las lecciones anteriores (ahora desde `comun`).
# Cada trozo es un diccionario con:
#
# | clave     | ejemplo                                   | para qué sirve                          |
# |-----------|-------------------------------------------|-----------------------------------------|
# | `id`      | `menu.md::Bebidas de autor::0`            | identificar el trozo (re-indexar sin duplicar) |
# | `fuente`  | `menu.md`                                 | **citar** y **filtrar** por documento   |
# | `seccion` | `Bebidas de autor`                        | citar con precisión                     |
# | `texto`   | `Carta de ... — Bebidas de autor\n- ...`  | lo que se convierte en vector y lee el LLM |

# %%
from comun import cargar_documentos, trocear_documentos

docs = cargar_documentos()
trozos = trocear_documentos(docs, tamano=600, solapamiento=100)
print(f"{len(docs)} documentos -> {len(trozos)} trozos\n")
for t in trozos[:3]:
    print(f"id={t['id']!r}")
    print(f"fuente={t['fuente']!r}  seccion={t['seccion']!r}")
    print(f"texto={t['texto'][:110]!r}...\n")

# %%
por_fuente = Counter(t["fuente"] for t in trozos)
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.barh(list(por_fuente), list(por_fuente.values()), color="#6b4f9e")
ax.set_xlabel("cantidad de trozos")
ax.set_title("Trozos por documento")
fig.tight_layout()
fig.savefig(DIR_SALIDAS / "n4_trozos_por_documento.png", dpi=120)
plt.show()
for fuente, n in por_fuente.items():
    print(f"  {fuente:28s} {n:3d} trozos")

# %% [markdown]
# ## 2. Indexar: embedding de cada trozo + guardarlo en Qdrant
#
# `comun.indexar` hace tres cosas:
#
# 1. Crea la colección si no existe (con las dimensiones del modelo de embeddings).
# 2. Calcula los embeddings **en lotes** (más rápido que de a uno).
# 3. Guarda cada trozo como un **punto**: vector + payload (el diccionario completo).
#
# Usamos `recrear=True` para empezar de cero cada vez que ejecutas la lección.

# %%
from comun import cliente_qdrant, indexar

inicio = time.perf_counter()
n = indexar(trozos, coleccion=COLECCION, recrear=True)
print(f"Indexé {n} trozos en '{COLECCION}' en {time.perf_counter() - inicio:.1f} s.")

qc = cliente_qdrant()
info = qc.get_collection(COLECCION)
print("Puntos en la colección:", qc.count(COLECCION).count)
print("Dimensiones de cada vector:", info.config.params.vectors.size)
print(f"Panel para mirarla: {QDRANT_URL}/dashboard#/collections/{COLECCION}")

# %% [markdown]
# Mira un punto tal como quedó guardado. El **payload** es exactamente el
# diccionario del trozo: por eso, cuando busquemos, recuperaremos el texto
# **y** sus metadatos de una sola vez.

# %%
puntos, _ = qc.scroll(COLECCION, limit=1, with_payload=True, with_vectors=True)
punto = puntos[0]
print("id del punto:", punto.id)
print("primeros 5 números del vector:", [round(x, 3) for x in punto.vector[:5]], "...")
print("payload:", {k: (v[:60] + "..." if isinstance(v, str) and len(v) > 60 else v) for k, v in punto.payload.items()})

# %% [markdown]
# ## 3. Recuperar los top-k trozos
#
# `comun.buscar(pregunta, k, coleccion)` convierte la pregunta en vector y le pide
# a Qdrant los `k` puntos más cercanos. Cada resultado trae su `score`
# (similitud coseno: más alto = más parecido).

# %%
from comun import buscar

pregunta = "¿Qué hago si la máquina muestra el error E-21?"
resultados = buscar(pregunta, k=4, coleccion=COLECCION)
print(f"Pregunta: {pregunta}\n")
for i, r in enumerate(resultados, start=1):
    print(f"[{i}] score={r['score']:.3f}  {r['fuente']} › {r['seccion']}")
    print(f"    {r['texto'][:120]!r}...")

# %% [markdown]
# ¿Qué `k` usar? Con `k` muy chico arriesgas dejar fuera el trozo correcto; con `k`
# muy grande llenas el prompt de ruido. Para trozos de ~600 caracteres, **k entre 3
# y 5** es un buen comienzo. Mira cómo cae el score a medida que bajas en la lista:

# %%
for r in buscar("¿Cuánto cuesta un latte?", k=8, coleccion=COLECCION):
    barra = "█" * int(r["score"] * 40)
    print(f"{r['score']:.3f} {barra:30s} {r['fuente']} › {r['seccion']}")

# %% [markdown]
# ## 4. Filtrar por metadatos
#
# Como cada punto lleva su `fuente`, podemos pedirle a Qdrant que busque **solo**
# dentro de un documento. Es útil cuando sabes dónde buscar. Ejemplo: "¿con cuánta
# anticipación hay que avisar?" significa cosas distintas para el equipo (cambios de
# turno, vacaciones, ausencias) y para un cliente (reservas). Un asistente para
# clientes debería mirar solo las preguntas frecuentes.

# %%
pregunta = "¿Con cuánta anticipación hay que avisar?"
print(f"Pregunta ambigua: {pregunta}\n")
print("Sin filtro:")
for r in buscar(pregunta, k=3, coleccion=COLECCION):
    print(f"  {r['score']:.3f}  {r['fuente']} › {r['seccion']}")
print("\nSolo en preguntas_frecuentes.md:")
for r in buscar(pregunta, k=3, coleccion=COLECCION, fuente="preguntas_frecuentes.md"):
    print(f"  {r['score']:.3f}  {r['fuente']} › {r['seccion']}")

# %% [markdown]
# ## 5. Re-indexar sin duplicar
#
# Cada punto recibe un id **estable** calculado a partir del `id` del trozo. Si
# vuelves a indexar los mismos trozos (sin `recrear`), Qdrant los **reemplaza** en
# vez de duplicarlos. Eso permite actualizar un documento sin borrar todo.

# %%
antes = qc.count(COLECCION).count
indexar(trozos, coleccion=COLECCION, recrear=False)
despues = qc.count(COLECCION).count
print(f"Puntos antes: {antes} · después de indexar otra vez: {despues}")
print("¡Iguales! No se duplicó nada." if antes == despues else "Ojo: se duplicaron puntos.")

# %% [markdown]
# La colección `n4_nebula` queda lista: la usaremos en las lecciones 4 y 5.
#
# ## 6. Lo que se embebe y lo que se guarda no son lo mismo
#
# Cada punto tiene dos partes que viajan juntas pero se usan distinto:
#
# ```
#   texto EMBEBIDO ──► embed() ──► vector     (esto es lo único que decide la búsqueda)
#   payload        ──────────────► se guarda  (se devuelve, se filtra y se muestra)
# ```
#
# Dos consecuencias que conviene tener claras:
#
# 1. **Lo que está solo en el payload no cambia el vector.** Si `fuente` o `seccion`
#    no aparecen en el texto embebido, no ayudan a encontrar el trozo (sí sirven para
#    filtrar y citar).
# 2. **El texto embebido puede ser distinto del que muestras.** Por ejemplo: embebes
#    "título — sección + trozo" (para que el vector tenga contexto) pero guardas y
#    muestras solo el trozo.
#
# Primero lo comprobamos: el mismo texto con dos payloads distintos da **el mismo vector**.

# %%
import numpy as np

from comun import embed

texto = "Cada domingo se remojan los portafiltros y las canastillas durante 20 minutos."
payload_a = {"fuente": "maquina_vesta_3000.md", "seccion": "Limpieza semanal", "texto": texto}
payload_b = {"fuente": "otra_cosa.md", "seccion": "Cualquier cosa", "texto": texto}
v_a, v_b = embed(payload_a["texto"])[0], embed(payload_b["texto"])[0]
print("¿Vectores idénticos aunque el payload cambió?", bool(np.allclose(v_a, v_b)))
con_encabezado = f"Manual de la máquina espresso Vesta 3000 — Limpieza semanal\n{texto}"
v_c = embed(con_encabezado)[0]
coseno = float(v_a @ v_c / (np.linalg.norm(v_a) * np.linalg.norm(v_c)))
print(f"Si el encabezado se escribe DENTRO del texto embebido, el vector sí cambia: coseno = {coseno:.3f}")

# %% [markdown]
# Ahora el experimento completo con dos colecciones:
#
# - `n4_crudo`: se embebe **solo el cuerpo** del trozo (sin "título — sección").
# - `n4_contexto`: se embebe **encabezado + cuerpo**, pero en el payload el campo
#   `texto` guarda solo el cuerpo (lo que mostrarías) y aparte `texto_embebido`.
#
# Las dos colecciones muestran exactamente el mismo texto al usuario; solo cambia lo
# que se convirtió en vector. Comparamos en qué puesto aparece el trozo correcto.

# %%
from qdrant_client.models import PointStruct

from comun import crear_coleccion


def cuerpo(trozo: dict) -> str:
    return trozo["texto"].split("\n", 1)[1]  # quita la primera línea "título — sección"


def indexar_con(coleccion: str, textos_embebidos: list[str]) -> None:
    crear_coleccion(coleccion, recrear=True)
    vectores = embed(textos_embebidos)
    qc.upsert(coleccion, points=[
        PointStruct(id=i, vector=v.tolist(),
                    payload={**t, "texto": cuerpo(t), "texto_embebido": e})
        for i, (t, v, e) in enumerate(zip(trozos, vectores, textos_embebidos))
    ])


indexar_con("n4_crudo", [cuerpo(t) for t in trozos])
indexar_con("n4_contexto", [t["texto"] for t in trozos])

preguntas_contexto = [
    ("¿En qué fecha nació la empresa?", "14 de marzo de 2019"),
    ("Soy alérgico a las nueces, ¿las bebidas son seguras?", "trazas de frutos secos"),
    ("¿Qué temperatura debe tener el agua del espresso?", "93 °C"),
    ("¿Qué ingredientes lleva el Eclipse?", "tónica"),
]


def puesto(pregunta: str, coleccion: str, dato: str) -> int:
    """Puesto del primer trozo que contiene el dato (99 si no está entre los 10 primeros)."""
    for i, r in enumerate(buscar(pregunta, k=10, coleccion=coleccion), start=1):
        if dato in r["texto"]:
            return i
    return 99


print(f"{'pregunta':55s} {'n4_crudo':>9s} {'n4_contexto':>12s}")
for p, dato in preguntas_contexto:
    a, b = puesto(p, "n4_crudo", dato), puesto(p, "n4_contexto", dato)
    print(f"{p:55s} {a:9d} {b:12d}   {'mejora' if b < a else ('empeora' if b > a else 'igual')}")

# %% [markdown]
# Con `bge-m3` (medido en esta máquina) las tres primeras preguntas pasan de
# **fallar el top-1** (puesto 2 o 3 en `n4_crudo`) a **acertar** (puesto 1 en
# `n4_contexto`): el encabezado aporta palabras ("Historia … — Fundación", "Alérgenos",
# "Receta base del espresso") que el cuerpo no tenía. La cuarta es honesta: el Eclipse baja del
# puesto 1 al 2, porque el encabezado "Carta … Bebidas de autor" se parece al de otros
# trozos de la carta. El encabezado ayuda en promedio, no siempre.
#
# Con 40 trozos casi todo cabe en el top-3 de todas formas; en un corpus de miles de
# trozos estas diferencias de puesto deciden si el dato llega o no al LLM.
#
# ## 7. Si haces esto → pasa esto: trozos duplicados
#
# En la vida real el mismo texto aparece muchas veces: la misma FAQ copiada en
# varios documentos, versiones casi iguales, y el **aviso legal** que va al pie de
# cada archivo. Cada copia es un punto más que compite en la búsqueda. Inyectamos en
# una colección de prueba (`n4_duplicados`) los trozos normales más:
#
# - 5 copias casi iguales del trozo del wifi (cambian espacios, mayúsculas o una palabra);
# - el mismo aviso legal pegado al pie de los 6 documentos.

# %%
trozo_wifi = next(t for t in trozos if "wifi" in t["seccion"].lower())
variantes = [
    trozo_wifi["texto"],
    trozo_wifi["texto"].replace(" ", "  "),
    trozo_wifi["texto"].upper(),
    trozo_wifi["texto"].replace("gratuito", "gratis"),
    trozo_wifi["texto"] + " ",
]
aviso = ("Aviso legal: este documento es propiedad de Nébula Café SpA y es de uso interno. "
         "Queda prohibida su reproducción total o parcial sin autorización.")
fuentes = sorted({t["fuente"] for t in trozos})
sucios = (trozos
          + [{**trozo_wifi, "id": f"copia_wifi_{i}", "fuente": f"faq_copia_{i}.md", "texto": v}
             for i, v in enumerate(variantes, start=1)]
          + [{"id": f"aviso::{f}", "fuente": f, "seccion": "Aviso legal", "texto": aviso} for f in fuentes])
indexar(sucios, coleccion="n4_duplicados", recrear=True)
print(f"Colección n4_duplicados: {qc.count('n4_duplicados').count} puntos "
      f"({len(trozos)} normales + {len(variantes)} copias del wifi + {len(fuentes)} avisos legales)\n")


def mostrar_top5(pregunta: str, coleccion: str) -> None:
    res = buscar(pregunta, k=5, coleccion=coleccion)
    print(f"Top-5 para '{pregunta}' en {coleccion}:")
    for r in res:
        print(f"  {r['score']:.3f}  {r['fuente']:28s} {r['texto'][:60]!r}")
    print(f"  -> fuentes distintas: {len({r['fuente'] for r in res})} · textos realmente distintos: "
          f"{len({' '.join(r['texto'].lower().split()) for r in res})}\n")


mostrar_top5("¿El wifi es gratis?", "n4_duplicados")
mostrar_top5("¿Puedo copiar los documentos internos?", "n4_duplicados")

# %% [markdown]
# El top-5 de la pregunta del wifi se llena de **copias del mismo dato**: el LLM
# recibiría cinco veces lo mismo y ningún otro trozo útil (espacio de contexto
# desperdiciado). La segunda pregunta trae varios avisos legales idénticos.
#
# Dos formas de deduplicar **antes de indexar**:
#
# 1. **Por hash** (huella digital del texto): normalizas (minúsculas, espacios
#    simples) y calculas un `sha1`. Dos textos con el mismo hash son idénticos. Atrapa
#    copias exactas y las que solo cambian espacios o mayúsculas. Es instantáneo.
# 2. **Por coseno > 0.95**: si dos trozos tienen vectores casi iguales, te quedas
#    con uno. Atrapa también las que cambian una palabra ("gratuito" → "gratis").

# %%
import hashlib


def huella(texto: str) -> str:
    return hashlib.sha1(" ".join(texto.lower().split()).encode("utf-8")).hexdigest()


def dedup_hash(lista: list[dict]) -> list[dict]:
    vistos, unicos = set(), []
    for t in lista:
        h = huella(t["texto"])
        if h not in vistos:
            vistos.add(h)
            unicos.append(t)
    return unicos


def dedup_coseno(lista: list[dict], umbral: float = 0.95) -> list[dict]:
    vectores = embed([t["texto"] for t in lista])
    vectores = vectores / np.linalg.norm(vectores, axis=1, keepdims=True)
    elegidos: list[int] = []
    for i in range(len(lista)):
        if all(vectores[i] @ vectores[j] <= umbral for j in elegidos):
            elegidos.append(i)
    return [lista[i] for i in elegidos]


tras_hash = dedup_hash(sucios)
tras_coseno = dedup_coseno(tras_hash)
print(f"Antes: {len(sucios)} trozos · tras hash: {len(tras_hash)} · tras hash + coseno > 0.95: {len(tras_coseno)}")
quitados = [t["id"] for t in tras_hash if t not in tras_coseno]
print("El coseno quitó además:", quitados)
indexar(tras_coseno, coleccion="n4_duplicados", recrear=True)
mostrar_top5("¿El wifi es gratis?", "n4_duplicados")

# %% [markdown]
# Ojo con el umbral: un coseno de 0.95 es "casi el mismo texto". Si lo bajas mucho
# (por ejemplo a 0.80) empezarás a borrar trozos **distintos** que solo hablan del
# mismo tema, como dos precios de la carta. Y conserva siempre la lista de fuentes
# del duplicado eliminado si te importa poder citar todas.
#
# ## 8. 🔎 Profundizar (opcional): ¿dónde se va el tiempo al indexar?
#
# Indexar tiene dos partes con costos muy distintos:
#
# ```
#   textos ──► Ollama (calcular embeddings, usa la GPU) ──► Qdrant (guardar puntos)
#               └── lento ──┘                               └── rápido ──┘
# ```
#
# Medimos por separado:
#
# 1. **Ollama**: trozos por segundo calculando embeddings en lotes de 1, 8 y 40.
# 2. **Qdrant**: puntos por segundo guardando 1024 puntos en lotes de 1, 16, 128 y
#    1024, con `wait=True` (esperar a que Qdrant confirme que el punto ya se puede
#    buscar) y `wait=False` (enviar y seguir sin esperar).
#
# Para Qdrant usamos vectores ya calculados (los 40 reales, repetidos con un poco de
# ruido), así medimos solo la base de datos.

# %%
from comun.config import MODELO_EMBEDDINGS
from qdrant_client.models import Distance, VectorParams

textos = [t["texto"] for t in trozos]
print("1) Ollama calculando embeddings de", len(textos), "trozos:")
tiempos_ollama = {}
for lote in (1, 8, 40):
    inicio = time.perf_counter()
    for i in range(0, len(textos), lote):
        embed(textos[i : i + lote])
    tiempos_ollama[lote] = time.perf_counter() - inicio
    print(f"   lote {lote:3d}: {tiempos_ollama[lote]:6.2f} s  -> {len(textos) / tiempos_ollama[lote]:7.1f} trozos/s")

vectores_reales = embed(textos)
rng = np.random.default_rng(0)
N = 1024
sinteticos = np.repeat(vectores_reales, -(-N // len(textos)), axis=0)[:N]
sinteticos = sinteticos + rng.normal(0, 0.01, sinteticos.shape).astype(np.float32)
COLECCION_VEL = "n4_velocidad"


def medir_qdrant(lote: int, esperar: bool) -> float:
    if qc.collection_exists(COLECCION_VEL):
        qc.delete_collection(COLECCION_VEL)
    qc.create_collection(COLECCION_VEL, vectors_config=VectorParams(size=sinteticos.shape[1], distance=Distance.COSINE))
    inicio = time.perf_counter()
    for i in range(0, N, lote):
        qc.upsert(COLECCION_VEL, wait=esperar,
                  points=[PointStruct(id=j, vector=sinteticos[j].tolist(), payload={"n": j})
                          for j in range(i, min(i + lote, N))])
    return time.perf_counter() - inicio


print(f"\n2) Qdrant guardando {N} puntos:")
print(f"   {'lote':>5s} {'wait=True':>18s} {'wait=False':>18s}")
for lote in (1, 16, 128, 1024):
    t_si, t_no = medir_qdrant(lote, True), medir_qdrant(lote, False)
    print(f"   {lote:5d} {N / t_si:12.0f} pts/s {N / t_no:12.0f} pts/s")

# %%
t_embed = tiempos_ollama[40]
inicio = time.perf_counter()
qc.upsert(COLECCION_VEL, wait=True,
          points=[PointStruct(id=j, vector=v.tolist(), payload={"n": j}) for j, v in enumerate(vectores_reales)])
t_qdrant = time.perf_counter() - inicio
fig, ax = plt.subplots(figsize=(8, 2.2))
ax.barh(["Qdrant (guardar)", f"Ollama ({MODELO_EMBEDDINGS})"], [t_qdrant, t_embed], color=["#2a9d8f", "#6b4f9e"])
ax.set_xlabel(f"segundos para indexar {len(textos)} trozos")
ax.set_title("¿Dónde se va el tiempo al indexar?")
fig.tight_layout()
fig.savefig(DIR_SALIDAS / "n4_tiempo_indexar.png", dpi=120)
plt.show()
print(f"Embeddings: {t_embed:.2f} s · Qdrant: {t_qdrant:.3f} s -> los embeddings son ~{t_embed / t_qdrant:.0f} veces más lentos.")

# %% [markdown]
# Y una trampa de `wait=False`: Qdrant responde "recibido" **antes** de que el punto
# esté listo para buscarse. Si buscas justo después, puede que todavía no aparezca.
# Lo probamos 30 veces: guardamos un punto nuevo y lo buscamos de inmediato.

# %%
encontrados = {True: 0, False: 0}
for esperar in (True, False):
    for intento in range(30):
        nuevo_id = 100_000 + intento + (0 if esperar else 1000)
        vector = rng.normal(0, 1, sinteticos.shape[1]).astype(np.float32)
        qc.upsert(COLECCION_VEL, wait=esperar, points=[PointStruct(id=nuevo_id, vector=vector.tolist())])
        r = qc.query_points(COLECCION_VEL, query=vector.tolist(), limit=1)
        encontrados[esperar] += bool(r.points) and r.points[0].id == nuevo_id
print(f"wait=True : encontrado al instante en {encontrados[True]} de 30 intentos")
print(f"wait=False: encontrado al instante en {encontrados[False]} de 30 intentos")
qc.delete_collection(COLECCION_VEL)

# %% [markdown]
# Qué observar:
#
# - **Los embeddings dominan**: en esta máquina, calcular los 40 vectores tomó
#   ≈ 0.9 s y guardarlos en Qdrant ≈ 0.03 s (unas 26 veces menos). Si indexar es
#   lento, optimiza primero ahí (lotes más grandes, un modelo más chico, la GPU).
#   También en Ollama el lote ayuda: de a 1 fueron ≈ 20 trozos/s; en lotes de 40, ≈ 46.
# - **Los lotes importan muchísimo en Qdrant**: con lote 1 haces 1024 viajes de ida
#   y vuelta por la red (≈ 76 puntos/s); con lote 1024, uno solo (≈ 2850 puntos/s
#   con `wait=True`): unas 37 veces más rápido.
# - **`wait=False`** siempre fue algo más rápido (≈ 4400 puntos/s con lote 1024), pero el punto puede
#   no estar buscable al instante. En un Qdrant local y pequeño casi siempre aparece
#   igual (por eso el conteo puede salir 30 de 30); en un servidor cargado, no. Para
#   ingestas masivas usa `wait=False` y espera al final; para "guardo y busco
#   enseguida" (como en un test), usa `wait=True` (es lo que hace `comun.indexar`).
#
# ## 🧪 Experimenta
#
# 1. Cambia `tamano=600` por `tamano=200` al trocear, vuelve a indexar y repite la
#    búsqueda del error E-21. ¿Cambian los scores? ¿Y el largo de los trozos?
# 2. Busca "¿Aceptan transferencias?" con `k=1` y luego con `k=5`. ¿En qué puesto
#    aparece el trozo de medios de pago?
# 3. Abre el panel de Qdrant (`/dashboard`) y busca la colección `n4_nebula`.
#    Mira el payload de un punto.
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué se guarda en el payload de cada punto y para qué sirve?
# 2. ¿Qué pasa si `k` es demasiado chico? ¿Y si es demasiado grande?
# 3. ¿Por qué re-indexar el mismo trozo no lo duplica?
#
# <details><summary>Respuestas</summary>
#
# 1. El trozo completo: id, fuente, sección y texto. Sirve para devolver el texto al
#    LLM, citar la fuente y filtrar búsquedas por documento.
# 2. Muy chico: puede quedar fuera el trozo con la respuesta. Muy grande: el prompt
#    se llena de ruido (y es más lento).
# 3. Porque el id del punto se calcula siempre igual a partir del id del trozo, y
#    `upsert` reemplaza el punto que ya tiene ese id.
#
# </details>
