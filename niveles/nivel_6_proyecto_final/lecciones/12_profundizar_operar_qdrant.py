# %% [markdown]
# # Lección 12 · 🔎 Profundizar: operar Qdrant como en producción (opcional)
#
# **Toda esta lección es opcional.** No la necesitas para el examen principal ni para el proyecto, pero responde
# preguntas que aparecen en cuanto tu app la usa más gente:
#
# 1. **Alias de colección**: cambiar de modelo de embeddings **sin apagar** la app (y volver atrás en un segundo).
# 2. **Snapshots**: una copia de seguridad de una colección, y cuánto tarda restaurarla vs re-indexar.
# 3. **Vectores en RAM vs en disco** (`on_disk`, *mmap*): la curva de calentamiento después de reiniciar.
# 4. **Shards** (fragmentos) y **réplicas**: cómo se reparte una colección entre varios servidores.
#
# **Tiempo estimado:** 45 minutos. **Necesitas:** Ollama (`bge-m3`; `nomic-embed-text` para la parte 1), Qdrant y
# Docker (parte 3: usa un Qdrant **desechable** en el puerto 6336, no el tuyo).

# %%
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    HnswConfigDiff,
    PointStruct,
    VectorParams,
)

from comun import (
    MODELO_EMBEDDINGS,
    QDRANT_URL,
    cargar_documentos,
    cliente_qdrant,
    embed,
    indexar,
    modelos_instalados,
    trocear_documentos,
)
from comun.config import DIR_SALIDAS

try:
    instalados = {m.removesuffix(":latest") for m in modelos_instalados()}
    qc = cliente_qdrant()
    qc.get_collections()
except Exception:
    raise SystemExit("❌ Necesito Ollama y Qdrant encendidos (abre Ollama y ejecuta `docker compose up -d`).")
DIR_SALIDAS.mkdir(exist_ok=True)
trozos = trocear_documentos(cargar_documentos())


def mensaje_qdrant(e: Exception) -> str:
    import re

    m = re.search(r'"error":"([^"]+)"', str(e))
    return m.group(1) if m else f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"


# %% [markdown]
# ## 1 · Alias: un "apodo" que apunta a una colección
#
# Tu app consulta siempre el **alias** `n6_nebula_activa`, nunca el nombre real de la colección.
# Para cambiar de modelo: indexas la colección nueva **por detrás** y, cuando está lista, mueves el alias.
#
# ```
#  ANTES                          DESPUÉS (un solo cambio atómico)
#  n6_nebula_activa ──▶ n6_nomic_768        n6_nebula_activa ──▶ n6_bge_1024
#                       n6_bge_1024 (lista)                      n6_nomic_768 (queda para volver atrás)
# ```
#
# **Atómico** = el "borrar el alias viejo" y "crear el nuevo" se aplican juntos, en una sola operación
# (`update_collection_aliases`): no existe ni un milisegundo sin alias.

# %%
ALIAS = "n6_nebula_activa"
HAY_NOMIC = "nomic-embed-text" in instalados
if not HAY_NOMIC:
    print("(nomic-embed-text no está instalado: me salto la parte 1. Instálalo con: ollama pull nomic-embed-text)")
else:
    def crear(nombre: str, modelo: str, prefijo: str) -> None:
        vectores = embed([prefijo + t["texto"] for t in trozos], modelo=modelo)
        if qc.collection_exists(nombre):
            qc.delete_collection(nombre)
        qc.create_collection(nombre, vectors_config=VectorParams(size=vectores.shape[1], distance=Distance.COSINE))
        qc.upsert(nombre, points=[PointStruct(id=i, vector=v.tolist(), payload={**t, "emb_modelo": modelo})
                                  for i, (t, v) in enumerate(zip(trozos, vectores))])

    crear("n6_nomic_768", "nomic-embed-text", "search_document: ")
    crear("n6_bge_1024", MODELO_EMBEDDINGS, "")
    for a in qc.get_aliases().aliases:  # limpiamos si quedó de una ejecución anterior
        if a.alias_name == ALIAS:
            qc.update_collection_aliases([DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=ALIAS))])
    qc.update_collection_aliases([CreateAliasOperation(create_alias=CreateAlias(collection_name="n6_nomic_768",
                                                                                 alias_name=ALIAS))])
    print("Colecciones creadas. Alias:", [(a.alias_name, a.collection_name) for a in qc.get_aliases().aliases
                                          if a.alias_name == ALIAS])

    PREGUNTA = "¿Qué código de cliente doy al llamar al soporte técnico?"
    VECTOR_POR_DIM = {768: embed("search_query: " + PREGUNTA, modelo="nomic-embed-text")[0].tolist(),
                      1024: embed(PREGUNTA, modelo=MODELO_EMBEDDINGS)[0].tolist()}

    def bucle_consultas(segundos: float, registro: list) -> None:
        """Simula la app: consulta el ALIAS sin parar. Elige el vector según la dimensión de la colección actual."""
        cliente = QdrantClient(url=QDRANT_URL)
        fin = time.perf_counter() + segundos
        while time.perf_counter() < fin:
            t = time.perf_counter()
            for intento in (1, 2):
                try:
                    dim = cliente.get_collection(ALIAS).config.params.vectors.size
                    r = cliente.query_points(ALIAS, query=VECTOR_POR_DIM[dim], limit=1, with_payload=True)
                    registro.append((t, "ok", r.points[0].payload["emb_modelo"], intento))
                    break
                except Exception as e:
                    msg = mensaje_qdrant(e)
                    # Si el alias cambió JUSTO entre leer la dimensión y consultar, la app relee y reintenta una vez
                    if intento == 1 and "dimension" in msg:
                        continue
                    registro.append((t, "ERROR", msg, intento))
                    break

    def mover_alias(destino: str, atomico: bool = True) -> None:
        borrar = DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=ALIAS))
        crear_op = CreateAliasOperation(create_alias=CreateAlias(collection_name=destino, alias_name=ALIAS))
        if atomico:
            qc.update_collection_aliases([borrar, crear_op])  # las dos en UNA operación
        else:
            qc.update_collection_aliases([borrar])            # ← mal: hay un hueco sin alias
            time.sleep(0.3)
            qc.update_collection_aliases([crear_op])

    def experimento(atomico: bool) -> list:
        registro: list = []
        hilo = threading.Thread(target=bucle_consultas, args=(3.0, registro))
        hilo.start()
        time.sleep(1.0)
        mover_alias("n6_bge_1024", atomico)   # cambio de modelo
        time.sleep(1.0)
        mover_alias("n6_nomic_768", atomico)  # vuelta atrás
        hilo.join()
        return registro

    for atomico in (True, False):
        registro = experimento(atomico)
        errores = [r for r in registro if r[1] == "ERROR"]
        modelos_vistos = [r[2] for r in registro if r[1] == "ok"]
        cambios = [modelos_vistos[0]] + [b for a, b in zip(modelos_vistos, modelos_vistos[1:]) if a != b]
        reintentos = sum(1 for r in registro if r[1] == "ok" and r[3] == 2)
        print(f"\nCambio {'ATÓMICO' if atomico else 'NO atómico (borrar, esperar, crear)'}: "
              f"{len(registro)} consultas en 3 s, errores: {len(errores)} "
              f"(reintentos por cambio de modelo en pleno vuelo: {reintentos})")
        print("   modelos que respondieron, en orden:", " → ".join(cambios))
        if errores:
            print("   ejemplo de error:", errores[0][2])

# %% [markdown]
# ### El error que el alias NO evita
#
# El alias cambia **qué colección** responde, pero no **con qué modelo** embebe la app la pregunta.
# Si mueves el alias a `n6_bge_1024` y la app sigue usando `nomic-embed-text`…

# %%
if HAY_NOMIC:
    mover_alias("n6_bge_1024")
    try:
        qc.query_points(ALIAS, query=VECTOR_POR_DIM[768], limit=1)
    except Exception as e:
        print("🛑 Alias → n6_bge_1024 con la pregunta embebida por nomic:", mensaje_qdrant(e))
    mover_alias("n6_nomic_768")
    print("\n👉 Por eso el cambio de alias y el cambio de modelo de la app se hacen JUNTOS, y conviene guardar el")
    print("   modelo en el payload (lección 3) para que la app lo lea y se niegue a mezclar.")
    qc.update_collection_aliases([DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=ALIAS))])

# %% [markdown]
# ## 2 · Snapshots: la copia de seguridad de una colección
#
# Un **snapshot** es un archivo con **todo** lo de una colección: vectores, payloads, configuración e índices.
# Restaurarlo no recalcula ni un embedding. Vamos a: crear un snapshot de `n6_app`, **descargarlo**,
# **borrar** la colección, **restaurarla** desde el archivo y comprobar que quedó idéntica.
#
# ⚠️ Si subiste tus propios archivos a `n6_app` (lección 6), quedan dentro del snapshot y vuelven al restaurar.
# Por si acaso, el archivo queda guardado en `salidas/n6_app.snapshot`.

# %%
COL = "n6_app"
if not qc.collection_exists(COL) or qc.count(COL).count == 0:
    indexar(trozos, COL)
    print(f"'{COL}' no existía: la indexé con los documentos de Nébula Café.")
PREGUNTAS_SNAP = ["¿Cuánto cuesta el Café Aurora?", "¿Qué significa el error E-47?", "¿Cómo se llama la red wifi?",
                  "¿Cuántos días de vacaciones tengo?", "¿Dónde se tuesta el café?"]
VECTORES_SNAP = embed(PREGUNTAS_SNAP)


def foto(coleccion: str) -> dict:
    info = qc.get_collection(coleccion)
    top5 = [[(str(p.id), round(p.score, 5)) for p in qc.query_points(coleccion, query=v.tolist(), limit=5).points]
            for v in VECTORES_SNAP]
    return {"points_count": info.points_count, "config": info.config.params.model_dump_json(), "top5": top5}


antes = foto(COL)
t0 = time.perf_counter()
snap = qc.create_snapshot(COL, wait=True)
archivo = DIR_SALIDAS / "n6_app.snapshot"
archivo.write_bytes(requests.get(f"{QDRANT_URL}/collections/{COL}/snapshots/{snap.name}", timeout=60).content)
t_crear = time.perf_counter() - t0
print(f"Snapshot creado y descargado en {t_crear:.2f} s → {archivo.name} ({archivo.stat().st_size / 1024:.0f} KB)")

qc.delete_collection(COL)
print("Colección borrada. ¿Existe?", qc.collection_exists(COL))
t0 = time.perf_counter()
r = requests.post(f"{QDRANT_URL}/collections/{COL}/snapshots/upload?priority=snapshot",
                  files={"snapshot": (archivo.name, archivo.read_bytes())}, timeout=120)
t_restaurar = time.perf_counter() - t0
print(f"Restaurada desde el archivo en {t_restaurar:.2f} s (HTTP {r.status_code})")
despues = foto(COL)
print("\n¿Igual que antes?")
print("   points_count:", antes["points_count"], "→", despues["points_count"], "✅" if antes["points_count"] == despues["points_count"] else "❌")
print("   configuración:", "✅ idéntica" if antes["config"] == despues["config"] else "❌ distinta")
print("   top-5 de 5 preguntas (ids y scores):", "✅ idénticos" if antes["top5"] == despues["top5"] else "❌ distintos")

t0 = time.perf_counter()
indexar(trocear_documentos(cargar_documentos()), "n6_reindexado", recrear=True)
t_reindexar = time.perf_counter() - t0
qc.delete_collection("n6_reindexado")
print(f"\nRestaurar: {t_restaurar:.2f} s  vs  re-indexar desde los archivos: {t_reindexar:.2f} s "
      f"(×{t_reindexar / max(t_restaurar, 1e-6):.1f})")
print("Con 40 trozos la diferencia es chica; con 1 millón de trozos re-indexar son HORAS de embeddings y restaurar,")
print("minutos. Además el snapshot no necesita los archivos originales ni que el modelo siga existiendo.")

# %% [markdown]
# ## 3 · Vectores en RAM vs en disco (`on_disk` y mmap)
#
# Por defecto Qdrant guarda los vectores **en RAM**: rapidísimo, pero 1 millón de vectores de 1024 floats son
# ~4 GB de memoria. Con `on_disk=True` los deja en un archivo y usa **mmap**: el sistema operativo trae a memoria
# solo las partes que se van usando (como abrir un libro solo en las páginas que lees).
#
# El precio: justo después de **reiniciar**, las primeras consultas leen del disco y son más lentas, hasta que
# lo usado queda en la caché del sistema (**calentamiento**). Lo medimos en un Qdrant desechable:
# 10 000 vectores en una colección en RAM y otra en disco, reiniciamos el contenedor y graficamos 200 consultas en orden.

# %%
COMPOSE = Path.cwd() / "operacion" / "docker-compose.qdrant-desechable.yml"
if not COMPOSE.exists():
    COMPOSE = Path(__file__).resolve().parent.parent / "operacion" / "docker-compose.qdrant-desechable.yml"
URL_D = "http://127.0.0.1:6336"


def esperar_listo(url: str, segundos: float = 60) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < segundos:
        try:
            if requests.get(f"{url}/readyz", timeout=1).ok:
                return time.perf_counter() - t0
        except requests.RequestException:
            pass
        time.sleep(0.2)
    raise RuntimeError("El Qdrant desechable no arrancó")


if shutil.which("docker") is None:
    print("(Docker no está disponible: me salto la parte 3)")
else:
    base = ["docker", "compose", "-f", str(COMPOSE)]
    subprocess.run(base + ["up", "-d"], capture_output=True, text=True, timeout=180)
    try:
        esperar_listo(URL_D)
        qd = QdrantClient(url=URL_D, timeout=60)
        rng = np.random.default_rng(42)
        datos = rng.normal(size=(10_000, 1024)).astype(np.float32)
        consultas = rng.normal(size=(200, 1024)).astype(np.float32)
        for nombre, en_disco in (("n6_ram", False), ("n6_disco", True)):
            if qd.collection_exists(nombre):
                qd.delete_collection(nombre)
            qd.create_collection(nombre, vectors_config=VectorParams(size=1024, distance=Distance.COSINE, on_disk=en_disco),
                                 hnsw_config=HnswConfigDiff(on_disk=en_disco))
            for i in range(0, len(datos), 1000):
                qd.upsert(nombre, points=[PointStruct(id=j, vector=datos[j].tolist()) for j in range(i, i + 1000)])
        def esperar_verde(nombre: str) -> None:  # que Qdrant termine de optimizar antes de medir
            for _ in range(300):
                if qd.get_collection(nombre).status.value == "green":
                    return
                time.sleep(0.2)

        for nombre in ("n6_ram", "n6_disco"):
            esperar_verde(nombre)
        print("Colecciones de 10 000 vectores creadas. Reiniciando el contenedor...")
        subprocess.run(["docker", "restart", "n6-qdrant-desechable"], capture_output=True, text=True, timeout=120)
        print(f"   listo de nuevo en {esperar_listo(URL_D):.1f} s")
        curvas = {"n6_disco": [], "n6_ram": []}
        for v in consultas:  # alternamos: consulta i en disco, consulta i en RAM (mismo momento, misma carga)
            for nombre in curvas:
                t0 = time.perf_counter()
                qd.query_points(nombre, query=v.tolist(), limit=5)
                curvas[nombre].append((time.perf_counter() - t0) * 1000)
        for nombre, tiempos in curvas.items():
            print(f"{nombre:<9} 1ª consulta {tiempos[0]:7.1f} ms · mediana de las 10 primeras "
                  f"{statistics.median(tiempos[:10]):6.1f} ms · mediana de las últimas 100 {statistics.median(tiempos[100:]):6.1f} ms")
        fig, eje = plt.subplots(figsize=(8, 3.8))
        for nombre, tiempos in curvas.items():
            eje.plot(range(1, 201), tiempos, label=nombre, linewidth=1)
        eje.set_yscale("log")
        eje.set_xlabel("consulta nº (en orden, justo después de reiniciar)")
        eje.set_ylabel("ms (escala log)")
        eje.set_title("Curva de calentamiento: vectores en RAM vs en disco")
        eje.legend()
        plt.tight_layout()
        ruta = DIR_SALIDAS / "n6_calentamiento_on_disk.png"
        plt.savefig(ruta, dpi=110)
        plt.show()
        print("Gráfico guardado en", ruta)
    finally:
        subprocess.run(base + ["down", "-v"], capture_output=True, text=True, timeout=180)
        print("Qdrant desechable y su volumen eliminados.")

# %% [markdown]
# **Cómo leerlo:** si la curva de `n6_disco` empieza más arriba y baja, eso es el calentamiento (leer del disco
# hasta que el sistema operativo guarda lo usado en su caché). En un PC con SSD y poca data puede ser casi
# invisible: con millones de vectores y un disco lento se nota mucho. La regla: **RAM si cabe; disco si no cabe**,
# aceptando que tras un reinicio las primeras consultas serán lentas (o "calentándolo" con consultas falsas).

# %% [markdown]
# ## 4 · Shards: partir una colección en pedazos
#
# Un **shard** (fragmento) es un pedazo de la colección. Con varios servidores (un **clúster**), cada uno guarda
# algunos shards: así una colección más grande que un solo servidor cabe, y las búsquedas se reparten.
#
# ```
#  colección (8 000 puntos), shard_number = 4
#  ┌───────────┬───────────┬───────────┬───────────┐
#  │ shard 0   │ shard 1   │ shard 2   │ shard 3   │   cada punto va a UN shard según su id
#  │ ~2000 pts │ ~2000 pts │ ~2000 pts │ ~2000 pts │
#  └─────┬─────┴─────┬─────┴─────┬─────┴─────┬─────┘
#     servidor A  servidor A  servidor B  servidor B    ← en un clúster; en tu PC, todos en el mismo
#
#  búsqueda: se pregunta a TODOS los shards a la vez y se juntan sus top-k → top-k final
# ```
#
# En tu PC (un solo servidor) igual puedes crear shards y ver cómo se reparten con `GET /collections/{c}/cluster`.

# %%
vectores_shards = np.random.default_rng(7).normal(size=(2000, 64)).astype(np.float32)
for n in (1, 2, 4, 8):
    nombre = f"n6_shards_{n}"
    if qc.collection_exists(nombre):
        qc.delete_collection(nombre)
    qc.create_collection(nombre, vectors_config=VectorParams(size=64, distance=Distance.COSINE), shard_number=n)
    qc.upsert(nombre, points=[PointStruct(id=i, vector=v.tolist()) for i, v in enumerate(vectores_shards)])
    info = requests.get(f"{QDRANT_URL}/collections/{nombre}/cluster", timeout=10).json()["result"]
    reparto = [s["points_count"] for s in info["local_shards"]]
    print(f"shard_number={n}: {info['shard_count']} shard(s) locales · puntos por shard: {reparto}")
    qc.delete_collection(nombre)
print("👉 En un solo PC los shards no te dan más capacidad (todo vive en el mismo disco y RAM). Sirven en un clúster,")
print("   y el número de shards se decide AL CREAR la colección: cambiarlo después obliga a re-shardear.")

# %% [markdown]
# ## 5 · Réplicas: copias para que un servidor caído no tumbe la app
#
# - `replication_factor = 2`: cada shard tiene **2 copias** en servidores distintos.
# - `write_consistency_factor = 2`: una escritura solo se confirma cuando **2 copias** la guardaron.
# - `read_consistency`: al leer, ¿basta **1** copia (rápido) o preguntas a la **mayoría** y te quedas con lo más nuevo?
#
# No necesitamos un clúster para entenderlo: lo simulamos con **tres diccionarios** como si fueran tres servidores.

# %%
class ClusterSimulado:
    def __init__(self, replication_factor: int, write_consistency_factor: int):
        self.nodos = {"A": {}, "B": {}, "C": {}}
        self.caidos: set[str] = set()
        self.rf, self.wcf = replication_factor, write_consistency_factor

    def _copias(self, clave: str) -> list[str]:
        inicio = sum(map(ord, clave)) % 3  # qué nodos guardan esta clave (siempre los mismos)
        return [list(self.nodos)[(inicio + i) % 3] for i in range(self.rf)]

    def escribir(self, clave: str, valor: str, version: int) -> str:
        vivos = [n for n in self._copias(clave) if n not in self.caidos]
        if len(vivos) < self.wcf:
            return f"❌ rechazada: solo {len(vivos)} copia(s) viva(s) y se exigen {self.wcf}"
        for n in vivos:
            self.nodos[n][clave] = (version, valor)
        return f"✅ guardada en {vivos}"

    def leer(self, clave: str, consistencia: str = "1") -> str:
        vivos = [n for n in self._copias(clave) if n not in self.caidos]
        necesarias = {"1": 1, "mayoria": self.rf // 2 + 1, "todas": self.rf}[consistencia]
        if len(vivos) < necesarias:
            return f"❌ no se puede leer con consistencia '{consistencia}' ({len(vivos)} de {necesarias} copias)"
        respuestas = [self.nodos[n].get(clave, (0, "∅")) for n in vivos[:necesarias]]
        return f"'{max(respuestas)[1]}' (preguntó a {vivos[:necesarias]})"


for rf, wcf in ((1, 1), (2, 1), (2, 2), (3, 2)):
    c = ClusterSimulado(rf, wcf)
    copias = c._copias("precio_aurora")
    c.escribir("precio_aurora", "$3.900", 1)
    c.caidos = {copias[0]}  # se cae el primer nodo que tenía el dato
    esc = c.escribir("precio_aurora", "$4.200", 2)
    print(f"\nreplication_factor={rf}, write_consistency_factor={wcf} · cae el nodo {copias[0]}")
    print(f"   escribir $4.200 → {esc}")
    print(f"   leer (consistencia 1)       → {c.leer('precio_aurora', '1')}")
    print(f"   leer (consistencia mayoría) → {c.leer('precio_aurora', 'mayoria')}")
print("\n👉 Más réplicas = aguantas caídas, pero gastas más disco y cada escritura espera más confirmaciones.")
print("   write_consistency_factor alto = no pierdes escrituras, pero si se caen nodos, se rechazan.")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. En la parte 1, cambia `time.sleep(0.3)` del cambio no atómico por `0.05`: ¿siguen apareciendo errores?
# 2. En la parte 3, sube a 50 000 vectores (ojo con la RAM de Docker). ¿Se nota más el calentamiento?
# 3. En la simulación, haz caer dos nodos (`c.caidos = {"A", "B"}`) con `replication_factor=3`. ¿Qué lecturas funcionan?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué la app debe consultar un alias y no el nombre real de la colección?
# 2. ¿Qué ventaja tiene restaurar un snapshot frente a re-indexar?
# 3. ¿Qué compras y qué pagas con `on_disk=True`?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque así puedes preparar una colección nueva (otro modelo, otro troceado) y cambiar el alias de una sola vez, sin tiempo caído y con vuelta atrás inmediata.
# 2. No recalcula embeddings ni necesita los archivos originales: es mucho más rápido con colecciones grandes y deja todo idéntico (configuración, ids, scores).
# 3. Compras memoria (los vectores no ocupan RAM) y pagas latencia, sobre todo en las primeras consultas tras un reinicio (calentamiento).
#
# </details>
