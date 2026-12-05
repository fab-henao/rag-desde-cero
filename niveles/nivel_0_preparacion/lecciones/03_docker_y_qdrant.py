# %% [markdown]
# # Lección 0.3 · Docker y Qdrant: tu base de datos en un contenedor
#
# **Objetivo:** entender qué hace Docker en este curso, ver el contenedor de Qdrant desde
# Python y hablar con la API REST de Qdrant (listar colecciones, crear y borrar una de prueba).
#
# **Tiempo estimado:** 25 minutos.
#
# **Qué necesitas encendido:** Docker Desktop y el contenedor de Qdrant. En la carpeta del proyecto:
#
# ```
# docker compose up -d     # arranca Qdrant en segundo plano
# docker compose ps        # comprueba que 'qdrant' está en marcha (running / Up)
# ```
#
# Cuando todo esté arriba, abre en el navegador el panel de Qdrant: <http://localhost:6333/dashboard>

# %%
# Celda 1: preparación.
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from comun.config import QDRANT_URL, RAIZ


def pedir_json(metodo: str, ruta: str, datos: dict | None = None, timeout: float = 10) -> dict:
    """Hace una petición HTTP (GET, PUT, DELETE...) a la API REST de Qdrant y devuelve el JSON."""
    cuerpo = json.dumps(datos).encode("utf-8") if datos is not None else None
    peticion = urllib.request.Request(
        f"{QDRANT_URL}{ruta}", data=cuerpo, method=metodo, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(peticion, timeout=timeout) as respuesta:
        return json.loads(respuesta.read().decode("utf-8"))


QDRANT_OK = False
try:
    info = pedir_json("GET", "/")
    QDRANT_OK = True
    print(f"✅ Qdrant responde en {QDRANT_URL}: {info['title']} (versión {info['version']})")
except Exception as error:
    print(f"❌ Qdrant no responde en {QDRANT_URL}: {error}")
    print("   👉 Abre Docker Desktop, espera 'Engine running' y ejecuta `docker compose up -d`.")
    print("⚠️  Las celdas que usan Qdrant se saltarán.")

# %% [markdown]
# ## 1. Docker en lenguaje llano
#
# Imagina la cocina de Nébula Café:
#
# - Una **imagen** es la *receta* del Café Aurora: dice exactamente qué lleva y cómo se prepara.
#   `qdrant/qdrant:latest` es la receta de Qdrant, publicada en internet (Docker Hub).
# - Un **contenedor** es una *taza preparada* con esa receta: algo que está funcionando ahora.
#   De una receta puedes preparar muchas tazas.
# - Un **puerto** es el número de *ventanilla* por donde se entrega el pedido. `"6333:6333"` en
#   `docker-compose.yml` conecta la ventanilla 6333 de tu PC con la 6333 del contenedor.
# - Un **volumen** es la *despensa*: un lugar fuera de la taza donde se guardan los datos.
#   Si tiras la taza (borras el contenedor), la despensa sigue llena.
#
# ```
#  Tu PC (Windows)
#  ┌──────────────────────────────────────────────────────────┐
#  │  Python ──▶ localhost:6333 ─┐                            │
#  │                             │ puerto "6333:6333"         │
#  │   Docker Desktop            ▼                            │
#  │   ┌────────────────────────────────┐   ┌──────────────┐  │
#  │   │ contenedor "qdrant"            │──▶│ volumen      │  │
#  │   │ (creado desde la imagen        │   │ qdrant_data  │  │
#  │   │  qdrant/qdrant:latest)         │   │ (tus datos)  │  │
#  │   └────────────────────────────────┘   └──────────────┘  │
#  └──────────────────────────────────────────────────────────┘
# ```
#
# Los comandos que más usarás (siempre desde la carpeta del proyecto, donde está `docker-compose.yml`):
#
# | Comando | Qué hace |
# |---|---|
# | `docker compose up -d` | crea y arranca los servicios en segundo plano (`-d`) |
# | `docker compose ps` | muestra qué contenedores del proyecto están corriendo |
# | `docker compose logs qdrant` | muestra lo que Qdrant ha escrito (añade `-f` para seguirlo en vivo) |
# | `docker compose stop` / `start` | pausa y reanuda sin borrar nada |
# | `docker compose down` | detiene y **borra los contenedores** (los volúmenes se conservan) |

# %% [markdown]
# ## 2. Ver el contenedor desde Python
#
# Python puede ejecutar comandos de la terminal con `subprocess`. Vamos a pedirle a Docker
# la misma tabla que verías con `docker compose ps`. Si Docker no está instalado o no está en
# el PATH, lo decimos con calma y seguimos.

# %%
if shutil.which("docker") is None:
    print("ℹ️  No encuentro el comando 'docker' en esta terminal. ¿Está instalado Docker Desktop?")
else:
    try:
        salida = subprocess.run(
            ["docker", "compose", "ps", "--format", "{{.Name}} | {{.Image}} | {{.State}} | {{.Ports}}"],
            cwd=RAIZ, capture_output=True, text=True, timeout=30,
        )
        if salida.returncode == 0 and salida.stdout.strip():
            print("Contenedores del proyecto (nombre | imagen | estado | puertos):")
            for linea in salida.stdout.strip().splitlines():
                print("   🐳", linea)
        elif salida.returncode == 0:
            print("ℹ️  Docker funciona, pero no hay contenedores del proyecto. Ejecuta `docker compose up -d`.")
        else:
            print("ℹ️  Docker respondió con un error (¿Docker Desktop está cerrado?):")
            print("   ", salida.stderr.strip()[:300])
    except Exception as error:
        print("ℹ️  No pude preguntar a Docker:", error)

# %% [markdown]
# ## 3. La API REST de Qdrant
#
# Igual que Ollama, Qdrant ofrece una "ventanilla" web. "REST" significa que cada cosa tiene su
# dirección (`/collections`, `/collections/nombre`...) y que el **método HTTP** dice qué hacer:
#
# | Método | Significado | Ejemplo |
# |---|---|---|
# | `GET` | leer | `GET /collections` → lista de colecciones |
# | `PUT` | crear | `PUT /collections/n0_prueba` → crea una colección |
# | `DELETE` | borrar | `DELETE /collections/n0_prueba` → la borra |
#
# Una **colección** es como una tabla o una carpeta: un lugar con nombre donde se guardan datos.
# Empecemos por ver cuáles existen.

# %%
if QDRANT_OK:
    colecciones = [c["name"] for c in pedir_json("GET", "/collections")["result"]["collections"]]
    print(f"Hay {len(colecciones)} colección(es):", ", ".join(colecciones) or "(ninguna todavía)")
    for nombre in colecciones[:5]:
        detalle = pedir_json("GET", f"/collections/{nombre}")["result"]
        print(f"   📦 {nombre}: {detalle.get('points_count', 0)} puntos guardados · estado {detalle['status']}")
    if not colecciones:
        print("   Es normal: las colecciones las crearás a partir del nivel 3.")

# %% [markdown]
# ## 4. Crear y borrar una colección de prueba
#
# Vamos a crear una colección diminuta llamada `n0_prueba` (en este curso cada nivel usa
# nombres con su prefijo: `n0_` es el tuyo ahora). Qdrant pide dos datos al crearla:
# `size` y `distance`. **No te preocupes por ellos todavía**: los entenderás en el nivel 3.
#
# La celda la crea y la borra enseguida, así que no alcanzarás a verla en el panel. Si quieres
# verla, cambia `BORRAR_AL_FINAL` a `False`, ejecuta y recarga <http://localhost:6333/dashboard>.

# %%
COLECCION_PRUEBA = "n0_prueba"
BORRAR_AL_FINAL = True

if QDRANT_OK:
    if COLECCION_PRUEBA in colecciones:
        print(f"La colección {COLECCION_PRUEBA} ya existía (quizá de un experimento anterior).")
    else:
        configuracion = {"vectors": {"size": 4, "distance": "Cosine"}}
        r = pedir_json("PUT", f"/collections/{COLECCION_PRUEBA}", configuracion)
        print(f"PUT /collections/{COLECCION_PRUEBA} →", r["result"], f"(status: {r['status']})")

    ahora = [c["name"] for c in pedir_json("GET", "/collections")["result"]["collections"]]
    print("¿Aparece en la lista?", "✅ sí" if COLECCION_PRUEBA in ahora else "❌ no")

    if BORRAR_AL_FINAL:
        r = pedir_json("DELETE", f"/collections/{COLECCION_PRUEBA}")
        print(f"DELETE /collections/{COLECCION_PRUEBA} →", r["result"], "(la borramos para dejar todo limpio)")

# %% [markdown]
# ## 5. ¿Qué pasa si preguntas por algo que no existe?
#
# Los errores también son información. Si pides una colección que no existe, Qdrant responde
# con un código HTTP **404** ("no encontrado"). `urllib` lo convierte en una excepción
# `HTTPError`, que podemos atrapar con `try/except` para dar un mensaje amable.

# %%
if QDRANT_OK:
    try:
        pedir_json("GET", "/collections/n0_no_existe")
    except urllib.error.HTTPError as error:
        cuerpo = json.loads(error.read().decode("utf-8"))
        print(f"Código HTTP {error.code}: {cuerpo['status']['error']}")
        print("👉 404 = la dirección existe en el servidor, pero esa colección no. Qdrant está bien.")

# Y si el servicio está apagado, el error es otro: "conexión rechazada" (nadie atiende la ventanilla).
try:
    urllib.request.urlopen("http://localhost:6399/collections", timeout=3)  # puerto donde no hay nada
except urllib.error.URLError as error:
    print("\nPuerto 6399 (vacío) →", type(error).__name__, ":", error.reason)
    print("👉 Este es el error que verás si Qdrant está apagado: nadie escucha en ese puerto.")

# %% [markdown]
# ## 🔎 Profundizar (opcional): ¿cuándo sobreviven tus datos?
#
# *Puedes saltarte este bloque.* Aquí comprobamos con datos reales la regla "el volumen es la despensa".
#
# Para no arriesgar **nunca** tu Qdrant de verdad (puerto 6333), el experimento usa dos Qdrant de prueba:
#
# - uno **con volumen**, definido en `niveles/nivel_0_preparacion/docker/compose_persistencia.yml`
#   (proyecto aparte `n0_persistencia`, puerto **6341**, volumen `n0_persistencia_datos`);
# - uno **sin volumen**, lanzado a mano: `docker run -d --name n0_sin_volumen -p 6340:6333 qdrant/qdrant`.
#
# En cada uno crea una colección con 3 puntos, hace la operación y vuelve a contar. Resultado medido en
# la máquina del curso (**antes** = 1 colección y 3 puntos):
#
# | Operación | Qué borra | Después: colecciones · puntos |
# |---|---|---|
# | `docker compose restart` | nada (para y arranca el **mismo** contenedor) | 1 · 3 ✅ |
# | `docker compose down` → `up -d` | el contenedor (se crea uno nuevo) | 1 · 3 ✅ (el volumen sigue ahí) |
# | `docker compose down -v` → `up -d` | contenedor **y volumen** (`-v` = *volumes*) | **0 · 0** ❌ |
# | `docker run` **sin** `-v`, luego `docker rm -f` → `docker run` otra vez | el contenedor, que guardaba los datos dentro | **0 · 0** ❌ |
#
# ```
#   down      : [contenedor] ✗   (volumen) ✔  → datos a salvo
#   down -v   : [contenedor] ✗   (volumen) ✗  → datos BORRADOS, sin papelera
#   sin -v    : [contenedor con los datos dentro] ✗ → datos BORRADOS
# ```
#
# **Regla:** `docker compose down -v` en la carpeta del curso **borra todas tus colecciones** (en el
# nivel 3 tardarás minutos en volver a indexar). Úsalo solo cuando quieras empezar de cero a propósito.
#
# Al final se usa `docker stats --no-stream` para ver cuánta **RAM** gasta cada Qdrant (en la máquina del
# curso: ~130 MiB el del curso, ~65 MiB uno vacío). Qdrant trabaja en la **CPU y la RAM**, no en la GPU.
#
# Pon `PROBAR_PERSISTENCIA = True` y ejecuta (necesita Docker; tarda ~15 s; lo limpia todo al terminar).

# %%
import time

PROBAR_PERSISTENCIA = False
COMPOSE_PRUEBA = RAIZ / "niveles" / "nivel_0_preparacion" / "docker" / "compose_persistencia.yml"
URL_CON_VOLUMEN = "http://localhost:6341"
URL_SIN_VOLUMEN = "http://localhost:6340"


def docker(*args: str) -> str:
    r = subprocess.run(["docker", *args], cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)} → {r.stderr.strip()[:300]}")
    return r.stdout


def compose_prueba(*args: str) -> str:
    return docker("compose", "-f", str(COMPOSE_PRUEBA), *args)


def http(metodo: str, url: str, datos: dict | None = None) -> dict:
    cuerpo = json.dumps(datos).encode("utf-8") if datos is not None else None
    pet = urllib.request.Request(url, data=cuerpo, method=metodo, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(pet, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def esperar_qdrant(url: str, segundos: float = 60) -> None:
    limite = time.time() + segundos
    while time.time() < limite:
        try:
            urllib.request.urlopen(f"{url}/readyz", timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"{url} no arrancó a tiempo")


def sembrar(url: str) -> None:
    """Crea la colección n0_persistencia con 3 puntos (vectores de 4 números)."""
    http("PUT", f"{url}/collections/n0_persistencia", {"vectors": {"size": 4, "distance": "Cosine"}})
    puntos = [{"id": i, "vector": [1.0, float(i), 0.0, 0.5]} for i in range(1, 4)]
    http("PUT", f"{url}/collections/n0_persistencia/points?wait=true", {"points": puntos})


def contar(url: str) -> tuple[int, int]:
    nombres = [c["name"] for c in http("GET", f"{url}/collections")["result"]["collections"]]
    puntos = sum(http("POST", f"{url}/collections/{n}/points/count", {"exact": True})["result"]["count"]
                 for n in nombres)
    return len(nombres), puntos


if PROBAR_PERSISTENCIA and shutil.which("docker"):
    filas = []
    try:
        compose_prueba("down", "-v")  # partir de cero (solo el proyecto de prueba)
        compose_prueba("up", "-d"); esperar_qdrant(URL_CON_VOLUMEN); sembrar(URL_CON_VOLUMEN)
        filas.append(("antes (recién creado, con volumen)", contar(URL_CON_VOLUMEN)))
        compose_prueba("restart"); esperar_qdrant(URL_CON_VOLUMEN)
        filas.append(("docker compose restart", contar(URL_CON_VOLUMEN)))
        compose_prueba("down"); compose_prueba("up", "-d"); esperar_qdrant(URL_CON_VOLUMEN)
        filas.append(("docker compose down → up -d", contar(URL_CON_VOLUMEN)))
        compose_prueba("down", "-v"); compose_prueba("up", "-d"); esperar_qdrant(URL_CON_VOLUMEN)
        filas.append(("docker compose down -v → up -d", contar(URL_CON_VOLUMEN)))
        compose_prueba("down", "-v")

        if "n0_sin_volumen" in docker("ps", "-a", "--format", "{{.Names}}").split():
            docker("rm", "-f", "n0_sin_volumen")
        docker("run", "-d", "--name", "n0_sin_volumen", "-p", "6340:6333", "qdrant/qdrant:latest")
        esperar_qdrant(URL_SIN_VOLUMEN); sembrar(URL_SIN_VOLUMEN)
        filas.append(("docker run SIN volumen", contar(URL_SIN_VOLUMEN)))
        print("RAM de cada Qdrant (docker stats):")
        nombres_stats = ["n0_sin_volumen"] + (["qdrant"] if QDRANT_OK else [])
        print(docker("stats", "--no-stream", "--format", "   {{.Name}}: {{.MemUsage}} · CPU {{.CPUPerc}}", *nombres_stats))
        docker("rm", "-f", "n0_sin_volumen")
        docker("run", "-d", "--name", "n0_sin_volumen", "-p", "6340:6333", "qdrant/qdrant:latest")
        esperar_qdrant(URL_SIN_VOLUMEN)
        filas.append(("docker rm -f → docker run otra vez", contar(URL_SIN_VOLUMEN)))
        docker("rm", "-f", "n0_sin_volumen")
    except Exception as error:
        print("ℹ️  El experimento se detuvo:", error)
        print("   Limpieza manual: docker rm -f n0_sin_volumen  y  docker compose -f", COMPOSE_PRUEBA, "down -v")
    print(f"{'Operación':<38} {'colecciones':>11} {'puntos':>7}")
    for paso, (c, p) in filas:
        print(f"{paso:<38} {c:>11} {p:>7}")
elif PROBAR_PERSISTENCIA:
    print("ℹ️  No encuentro el comando 'docker'.")
else:
    print("🔎 Bloque opcional desactivado: pon PROBAR_PERSISTENCIA = True para ver la tabla en tu PC.")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. **Los logs:** en la terminal ejecuta `docker compose logs qdrant --tail 20`. Luego vuelve a
#    correr la celda 4 y repite el comando: ¿ves las peticiones `PUT` y `DELETE`?
# 2. **El volumen funciona:** pon `BORRAR_AL_FINAL = False`, ejecuta la celda 4, luego en la
#    terminal `docker compose down` y `docker compose up -d`. Ejecuta la celda 3: ¿sigue `n0_prueba`?
#    (Al terminar, vuelve a poner `True` y ejecuta la celda 4 para borrarla.)
# 3. **Apaga y mira el error:** `docker compose stop qdrant`, ejecuta la celda 1 y compara el
#    mensaje con el de la celda 5. Después `docker compose start qdrant`.
# 4. **El panel:** abre <http://localhost:6333/dashboard> y busca la colección `nebula_cafe` si existe.

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. Con tus palabras: ¿qué diferencia hay entre una imagen y un contenedor?
# 2. ¿Por qué tus colecciones sobreviven a un `docker compose down`?
# 3. ¿Qué significa recibir un 404 de Qdrant, comparado con "conexión rechazada"?
# 4. ¿Qué diferencia hay entre `docker compose down` y `docker compose down -v`?
#
# <details><summary>Respuestas (no mires antes de pensarlo)</summary>
#
# 1. La imagen es la receta (fija, se descarga); el contenedor es una instancia en marcha creada
#    a partir de ella. De una imagen puedes crear varios contenedores.
# 2. Porque los datos se guardan en el volumen `qdrant_data`, que vive fuera del contenedor.
#    `down` borra contenedores, no volúmenes (salvo que añadas `-v`).
# 3. 404: Qdrant está encendido y te contestó, pero lo que pediste no existe. Conexión rechazada:
#    no hay ningún programa escuchando en ese puerto (Qdrant o Docker están apagados).
# 4. `down` borra los contenedores y conserva los volúmenes (tus colecciones siguen); `down -v` borra
#    también los volúmenes: todas tus colecciones desaparecen, sin papelera.
#
# </details>
