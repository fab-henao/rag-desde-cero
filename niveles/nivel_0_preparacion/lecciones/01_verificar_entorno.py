# %% [markdown]
# # Lección 0.1 · ¿Está todo listo? Verifica tu laboratorio
#
# **Objetivo:** comprobar, una por una, las piezas que vas a usar en todo el curso
# (Python, el entorno `.venv`, Ollama, los modelos y Qdrant) y saber arreglar cada fallo.
#
# **Tiempo estimado:** 20 minutos.
#
# **Qué necesitas encendido:** nada obligatorio. Justamente esta lección te dice qué falta.
# Lo ideal es tener abierto Docker Desktop (con Qdrant arrancado) y Ollama.
#
# **Cómo usar este archivo en VS Code:** cada bloque que empieza con `# %%` es una *celda*.
# Haz clic en **Run Cell** (encima de la celda) o pulsa **Shift+Enter** para ejecutarla.
# Si VS Code te pregunta qué kernel usar, elige el Python de la carpeta `.venv` del proyecto.
#
# También puedes correr el archivo completo desde la terminal (en la raíz del proyecto):
#
# ```
# uv run python niveles/nivel_0_preparacion/lecciones/01_verificar_entorno.py
# ```

# %%
# Celda 1: preparación. Solo importamos herramientas de la biblioteca estándar de Python
# (y la configuración del curso). Así, aunque falte algo, esta lección siempre puede correr.
import importlib.util
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

try:  # que los emojis ✅/❌ se vean bien también en terminales antiguas de Windows
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from comun.config import DIR_SALIDAS, MODELO_EMBEDDINGS, MODELO_LLM, OLLAMA_URL, QDRANT_URL, RAIZ

# Aquí iremos guardando el resultado de cada comprobación: nombre -> (ok, cómo arreglarlo)
resultados: dict[str, tuple[bool, str]] = {}


def anotar(nombre: str, ok: bool, arreglo: str = "") -> None:
    """Guarda el resultado de una comprobación y lo imprime al momento."""
    resultados[nombre] = (ok, arreglo)
    print(("✅ " if ok else "❌ ") + nombre)
    if not ok and arreglo:
        print("   👉 Cómo arreglarlo:", arreglo)


def pedir_json(url: str, timeout: float = 5) -> dict:
    """Hace una petición GET a una URL y devuelve la respuesta convertida a diccionario."""
    with urllib.request.urlopen(url, timeout=timeout) as respuesta:
        return json.loads(respuesta.read().decode("utf-8"))


print("Carpeta del proyecto:", RAIZ)
print("Ollama debería estar en:", OLLAMA_URL)
print("Qdrant debería estar en:", QDRANT_URL)

# %% [markdown]
# ## 1. Python y el entorno virtual `.venv`
#
# `uv` crea una carpeta `.venv` con **un Python solo para este proyecto** y sus librerías.
# Es como la caja de herramientas propia de un taller: lo que instales aquí no desordena
# otros proyectos de tu computador.
#
# Vamos a comprobar dos cosas:
# - que la versión de Python sea 3.11 o superior (el proyecto usa 3.12);
# - que estemos usando el Python de `.venv` y no otro (por ejemplo, el de Microsoft Store).

# %%
version = sys.version_info
anotar(
    f"Python {version.major}.{version.minor}.{version.micro}",
    version >= (3, 11),
    "Instala Python 3.12 con uv: `uv python install 3.12` y luego `uv sync`.",
)

print("   Ejecutable en uso:", sys.executable)
en_venv = Path(sys.prefix).resolve() == (RAIZ / ".venv").resolve()
anotar(
    "Usando el Python del entorno .venv del proyecto",
    en_venv,
    "En la terminal usa `uv run python ...`. En VS Code: Ctrl+Shift+P → 'Python: Select Interpreter' "
    "→ elige `.venv\\Scripts\\python.exe` (y el mismo como kernel de Jupyter).",
)

# %% [markdown]
# ## 2. Las librerías del curso
#
# Cuando ejecutas `uv sync`, `uv` lee `pyproject.toml` y `uv.lock` e instala en `.venv`
# exactamente las librerías que el curso necesita. Comprobamos que estén las principales.
# `importlib.util.find_spec` mira si un paquete se puede importar, sin importarlo.

# %%
paquetes = {
    "ollama": "hablar con la IA local",
    "qdrant_client": "hablar con la base de datos vectorial",
    "numpy": "trabajar con vectores",
    "matplotlib": "hacer gráficos",
    "rich": "la interfaz del comando `curso`",
}
faltan_paquetes = [p for p in paquetes if importlib.util.find_spec(p) is None]
for paquete, para_que in paquetes.items():
    estado = "✔" if paquete not in faltan_paquetes else "✘"
    print(f"   {estado} {paquete:<14} → {para_que}")
anotar(
    "Librerías del curso instaladas",
    not faltan_paquetes,
    f"Faltan {faltan_paquetes}. Ejecuta `uv sync` en la carpeta del proyecto.",
)

# %% [markdown]
# ## 3. Ollama: tu IA local
#
# Ollama es un programa que corre modelos de IA **en tu propio computador** y los ofrece
# a través de una pequeña API web en el puerto **11434**. Una API es una "ventanilla":
# tu código le hace una petición HTTP y Ollama le contesta con datos en formato JSON.
#
# Probamos la ventanilla más simple: `GET /api/version`.

# %%
ollama_ok = False
try:
    datos = pedir_json(f"{OLLAMA_URL}/api/version")
    ollama_ok = True
    anotar(f"Ollama responde en {OLLAMA_URL} (versión {datos.get('version')})", True)
except Exception as error:
    anotar(
        f"Ollama no responde en {OLLAMA_URL}",
        False,
        "Abre la aplicación Ollama desde el menú Inicio (aparece una llama en la bandeja del reloj). "
        f"Detalle técnico: {error}",
    )

# %% [markdown]
# ## 4. ¿Están descargados los modelos?
#
# Un **modelo** es el "cerebro" que Ollama ejecuta. En el curso usamos dos:
#
# | Modelo | Para qué sirve | Lo verás a fondo en |
# |---|---|---|
# | `bge-m3` | convierte texto en números (embeddings) | nivel 2 |
# | `gemma3:4b` | redacta respuestas (es el LLM) | nivel 1 |
#
# `GET /api/tags` devuelve la lista de modelos descargados (lo mismo que `ollama list`).
#
# **Detalle importante:** los nombres tienen una *etiqueta* después de los dos puntos.
# Si no la escribes, Ollama asume `:latest`. Por eso `bge-m3` y `bge-m3:latest` son el mismo
# modelo. En el **ejercicio 0.1** escribirás tú mismo una función que entienda esto.

# %%
instalados: list[str] = []
if ollama_ok:
    instalados = [m["name"] for m in pedir_json(f"{OLLAMA_URL}/api/tags")["models"]]
    print("   Modelos descargados en este computador:", ", ".join(instalados) or "(ninguno)")


def con_etiqueta(nombre: str) -> str:
    """'bge-m3' -> 'bge-m3:latest'. Si ya trae etiqueta ('gemma3:4b'), la deja igual."""
    return nombre if ":" in nombre else f"{nombre}:latest"


instalados_completos = {con_etiqueta(m) for m in instalados}
for papel, modelo in [("embeddings", MODELO_EMBEDDINGS), ("lenguaje (LLM)", MODELO_LLM)]:
    anotar(
        f"Modelo de {papel} '{modelo}' descargado",
        con_etiqueta(modelo) in instalados_completos,
        f"En PowerShell: `ollama pull {modelo}` (descarga una sola vez; luego queda en tu disco)."
        if ollama_ok
        else "Primero arranca Ollama (ver arriba).",
    )

# %% [markdown]
# ### 4.b El "DNI" de cada modelo: el *digest* (la columna ID de `ollama list`)
#
# Ejecuta `ollama list` en PowerShell. Verás algo así (estos son los de la máquina donde se
# escribió el curso):
#
# ```
# NAME                       ID              SIZE      MODIFIED
# gemma3:4b                  68ceab7e468a    3.4 GB    5 hours ago
# bge-m3:latest              790764642607    1.2 GB    5 hours ago
# ```
#
# - **NAME** es la *etiqueta*: un nombre cómodo, como "la versión más reciente" (`:latest`).
# - **ID** son los 12 primeros caracteres del **digest**: una huella (un *hash* SHA-256) calculada a
#   partir de los archivos del modelo. Si cambia **un solo número** del modelo, cambia el digest.
#
# Analogía: la etiqueta es "el café del día"; el digest es el número de lote del paquete.
# "El café del día" puede ser otro mañana; el lote no cambia nunca.
#
# **Por qué te importa:** `bge-m3:latest` puede apuntar a otro archivo si un día haces
# `ollama pull bge-m3` y los autores publicaron una versión nueva. Mismo nombre, **otro digest**,
# y los vectores que genere ya no serán comparables con los que guardaste antes en Qdrant.
# Regla práctica: **si cambia el digest del modelo de embeddings, re-indexa** (vuelve a convertir
# y guardar todos los documentos). Lo usarás en el nivel 6; por eso guardamos ahora una "foto"
# de los digest en `salidas/digests.json`.

# %%
if ollama_ok:
    modelos_api = pedir_json(f"{OLLAMA_URL}/api/tags")["models"]
    print(f"   {'NAME':<26} {'ID (12 primeros)':<17} digest completo (64 caracteres hexadecimales)")
    for m in modelos_api:
        print(f"   {m['name']:<26} {m['digest'][:12]:<17} {m['digest'][:24]}…")

    DIR_SALIDAS.mkdir(exist_ok=True)
    ruta_digests = DIR_SALIDAS / "digests.json"
    foto = {m["name"]: m["digest"] for m in modelos_api}
    anterior = {}
    if ruta_digests.exists():
        try:
            anterior = json.loads(ruta_digests.read_text(encoding="utf-8")).get("modelos", {})
        except Exception:
            anterior = {}
    clave_emb = con_etiqueta(MODELO_EMBEDDINGS)
    if anterior.get(clave_emb) and foto.get(clave_emb) and anterior[clave_emb] != foto[clave_emb]:
        print(f"\n⚠️  ¡El digest de {clave_emb} CAMBIÓ desde la última foto! "
              f"{anterior[clave_emb][:12]} → {foto[clave_emb][:12]}")
        print("   Los vectores que guardaste antes ya no son comparables: re-indexa tus colecciones.")
    elif anterior:
        print(f"\n✅ El digest de {clave_emb} es el mismo que en la foto anterior: tus índices siguen valiendo.")
    ruta_digests.write_text(
        json.dumps({"modelos": foto, "anterior": anterior or None}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("📸 Foto de digests guardada en:", ruta_digests)

# %% [markdown]
# ## 5. Qdrant: la base de datos vectorial (corre en Docker)
#
# Qdrant guardará los trozos de los documentos de Nébula Café para buscarlos por significado.
# Corre dentro de un **contenedor de Docker** y expone su API en el puerto **6333**.
#
# `GET /readyz` es la forma más corta de preguntarle "¿estás listo?". Si contesta, también
# sabemos que Docker Desktop está encendido (el contenedor no puede correr sin él).

# %%
try:
    with urllib.request.urlopen(f"{QDRANT_URL}/readyz", timeout=5) as r:
        texto = r.read().decode("utf-8")
    anotar(f"Qdrant responde en {QDRANT_URL} ('{texto}')", True)
except Exception as error:
    anotar(
        f"Qdrant no responde en {QDRANT_URL}",
        False,
        "1) Abre Docker Desktop y espera a que diga 'Engine running'. "
        "2) En la carpeta del proyecto: `docker compose up -d`. "
        "3) Comprueba con `docker compose ps` que 'qdrant' está en marcha. "
        f"Detalle técnico: {error}",
    )

# %% [markdown]
# ## 6. Dos avisos útiles: el archivo `.env` y OneDrive
#
# - `.env` guarda tu configuración (URLs y nombres de modelos). Si no existe, el curso usa
#   valores por defecto, así que no es un error; pero conviene tenerlo para cambiar de modelo.
# - Si el proyecto vive dentro de **OneDrive**, la sincronización puede bloquear archivos de
#   `.venv` justo cuando `uv` los quiere reemplazar ("Acceso denegado"). No es grave: más
#   abajo te decimos cómo evitarlo.

# %%
if (RAIZ / ".env").exists():
    print("ℹ️  Hay un archivo .env: usando modelos", MODELO_EMBEDDINGS, "y", MODELO_LLM)
else:
    print("ℹ️  No hay .env (se usan valores por defecto). Puedes crearlo con: copy .env.example .env")

if "onedrive" in str(RAIZ).lower():
    print("ℹ️  El proyecto está dentro de OneDrive. Si `uv sync` falla con 'Acceso denegado':")
    print("    - cierra los kernels de VS Code y pausa la sincronización de OneDrive mientras corre uv;")
    print("    - marca la carpeta como 'Mantener siempre en este dispositivo';")
    print("    - si sigue fallando, borra .venv y repite `uv sync` (o mueve el proyecto a C:\\proyectos).")

# %% [markdown]
# ### 6.b ¿De dónde sale cada valor de configuración?
#
# Todo el curso lee sus ajustes de `comun.config`. Ese archivo hace, para cada ajuste:
#
# ```
#   OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
#                          ───────────   ────────────────────────
#                          1.º busca esto     2.º si no está, usa esto (valor por defecto)
#                          en el entorno
#                          (lo carga de .env)
# ```
#
# Así, **ningún archivo del curso escribe el nombre del modelo "a fuego"**: si mañana cambias
# `MODELO_EMBEDDINGS` en `.env`, cambian a la vez la lección, los ejercicios, el laboratorio y la app.
# Si cada archivo tuviera escrito `"bge-m3"`, tendrías que cambiarlo en veinte sitios… y si se te
# olvidara uno, ese archivo usaría otro modelo sin avisar.
#
# Esta celda te enseña el valor que se está usando y **de dónde vino**.

# %%
import os

from dotenv import dotenv_values

POR_DEFECTO = {
    "MODELO_EMBEDDINGS": "bge-m3",
    "MODELO_LLM": "gemma3:4b",
    "OLLAMA_URL": "http://127.0.0.1:11434",
    "QDRANT_URL": "http://localhost:6333",
}
en_archivo_env = dotenv_values(RAIZ / ".env") if (RAIZ / ".env").exists() else {}
valores_usados = {
    "MODELO_EMBEDDINGS": MODELO_EMBEDDINGS,
    "MODELO_LLM": MODELO_LLM,
    "OLLAMA_URL": OLLAMA_URL,
    "QDRANT_URL": QDRANT_URL,
}
print(f"   {'AJUSTE':<18} {'VALOR EN USO':<26} DE DÓNDE VIENE")
for clave, valor in valores_usados.items():
    if clave in en_archivo_env and en_archivo_env[clave] == valor:
        origen = "archivo .env"
    elif clave in os.environ and os.environ[clave] == valor:
        # load_dotenv NO pisa una variable que ya existía en Windows: la del sistema gana a .env
        origen = "variable de entorno de Windows (gana a .env)"
    else:
        origen = "valor por defecto de comun/config.py"
    aviso = "" if valor == POR_DEFECTO[clave] else "   ← distinto del valor por defecto"
    print(f"   {clave:<18} {valor:<26} {origen}{aviso}")

# %% [markdown]
# ## 7. El informe final
#
# Juntamos todo en un resumen y lo guardamos en `salidas/informe_entorno.txt`.
# Si algo falló, ese archivo es justo lo que conviene mostrarle a quien te ayude.

# %%
lineas = [("✅ " if ok else "❌ ") + nombre for nombre, (ok, _) in resultados.items()]
correctas = sum(ok for ok, _ in resultados.values())
lineas.append("")
lineas.append(f"{correctas} de {len(resultados)} comprobaciones OK")
informe = "\n".join(lineas)

print("=" * 60)
print(informe)
print("=" * 60)

DIR_SALIDAS.mkdir(exist_ok=True)
ruta_informe = DIR_SALIDAS / "informe_entorno.txt"
ruta_informe.write_text(informe, encoding="utf-8")
print("Informe guardado en:", ruta_informe)

if correctas == len(resultados):
    print("\n🎉 ¡Tu laboratorio está listo! Sigue con la lección 02_hola_ia_local.py")
else:
    print("\n🔧 Arregla los ❌ siguiendo los 👉 de arriba y vuelve a ejecutar esta lección.")
    print("   (Es normal: casi todo el mundo tiene que arreglar algo la primera vez.)")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. **Apaga Qdrant a propósito:** en la terminal ejecuta `docker compose stop qdrant` y vuelve a
#    correr la celda 5. Mira el mensaje de error. Luego `docker compose start qdrant` y repite.
# 2. **Pide un modelo que no tienes:** cambia temporalmente `MODELO_LLM` en tu `.env` por
#    `gemma3:27b`, reinicia el kernel y ejecuta la celda 4. ¿Qué te sugiere? (Después déjalo como estaba.)
# 3. **Abre la ventanilla en el navegador:** visita `http://localhost:11434/api/tags` y
#    `http://localhost:6333/collections`. ¡Es el mismo JSON que lee Python!
# 4. **Compara con la terminal:** ejecuta `ollama list` y compara la lista con la que imprimió la celda 4.
#    Fíjate en la columna **ID**: son los 12 primeros caracteres del digest que imprimió la celda 4.b.
# 5. **¿Qué Python estás usando de verdad?** En PowerShell, en la carpeta del proyecto, ejecuta:
#
#    ```
#    python -c "import sys; print(sys.executable)"
#    uv run python -c "import sys, numpy; print(sys.executable, numpy.__version__)"
#    ```
#
#    Compara las dos rutas. En la máquina del curso salió:
#
#    | Comando | Ruta del Python | ¿Tiene numpy? |
#    |---|---|---|
#    | `python ...` | `C:\Users\...\AppData\Local\Python\pythoncore-3.15-64\python.exe` (el de Windows) | no → `ModuleNotFoundError: No module named 'numpy'` |
#    | `uv run python ...` | `...\rag-desde-cero\.venv\Scripts\python.exe` | sí → `2.5.5` |
#
#    Prueba también `python -c "import numpy"`: si ves `ModuleNotFoundError`, acabas de comprobar por
#    qué el curso siempre dice `uv run`. (Si `python` abre la Microsoft Store, es que Windows no tiene
#    otro Python: también es normal.)
# 6. **Cambia de modelo de embeddings sin tocar código** (y vuelve atrás):
#    1. En tu `.env` cambia `MODELO_EMBEDDINGS=bge-m3` por `MODELO_EMBEDDINGS=nomic-embed-text`
#       (si no lo tienes: `ollama pull nomic-embed-text`, 274 MB).
#    2. Reinicia el kernel (botón *Restart* de VS Code: `comun.config` solo lee `.env` al importarse).
#    3. Ejecuta la celda 6.b: `MODELO_EMBEDDINGS` dirá `nomic-embed-text` y "archivo .env".
#    4. En una celda nueva: `import comun; print(comun.embed(["hola"]).shape)`.
#       Antes salía `(1, 1024)`; ahora sale `(1, 768)`. **Mismo código, otro modelo, otro tamaño de vector.**
#    5. ⚠️ **Aviso importante:** nunca mezcles modelos en una misma colección. Un vector de `bge-m3` y
#       uno de `nomic-embed-text` son "idiomas" distintos: comparar uno con otro no significa nada (y si
#       los tamaños no coinciden, Qdrant directamente da error). Si cambias de modelo, hay que re-indexar.
#    6. **Restaura** `MODELO_EMBEDDINGS=bge-m3` y reinicia el kernel otra vez.
#
# ## 🔧 Taller de fallos: provócalos tú (con red de seguridad)
#
# Los errores dan menos miedo cuando los has visto a propósito. Primero ejecuta el verificador con todo
# bien (`uv run python niveles/nivel_0_preparacion/lecciones/01_verificar_entorno.py`): todo ✅.
# Luego, uno por uno: **provoca → copia el mensaje exacto → arregla → vuelve a ejecutar el verificador**
# hasta ver todo ✅ otra vez. Copia la tabla en tus notas y rellena la columna del medio:
#
# | # | Provoca el fallo | Mensaje exacto que ves (rellénalo tú) | Arreglo |
# |---|---|---|---|
# | 1 | Cierra Docker Desktop (clic derecho en la ballena → *Quit*) y ejecuta el verificador y `docker compose ps` | | |
# | 2 | En `.env` pon `MODELO_LLM=gemma3:27b` (no lo tienes) y ejecuta el verificador | | |
# | 3 | Ejecuta el verificador con `python niveles/nivel_0_preparacion/lecciones/01_verificar_entorno.py` (sin `uv run`) | | |
# | 4 | `docker compose stop qdrant`, luego `docker run -d --name n0_intruso -p 6333:6333 qdrant/qdrant` y después `docker compose start qdrant` | | |
#
# <details><summary>Lo que deberías ver (compáralo cuando termines)</summary>
#
# 1. Verificador: `❌ Qdrant no responde ... [WinError 10061] ... denegó expresamente dicha conexión`.
#    `docker compose ps`: `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`.
#    Arreglo: abre Docker Desktop, espera *Engine running* (Qdrant vuelve solo gracias a `restart: unless-stopped`;
#    si no, `docker compose up -d`).
# 2. `❌ Modelo de lenguaje (LLM) 'gemma3:27b' descargado` con el 👉 `ollama pull gemma3:27b`.
#    Arreglo: vuelve a `MODELO_LLM=gemma3:4b` y reinicia el kernel (no hace falta descargar 17 GB).
# 3. `ModuleNotFoundError: No module named 'comun'` (o `'dotenv'`): ese Python no es el de `.venv`.
#    Arreglo: `uv run python ...`.
# 4. `docker compose start qdrant` falla con `Bind for 0.0.0.0:6333 failed: port is already allocated`.
#    **Ojo:** el verificador quizá diga ✅ Qdrant… ¡porque responde el intruso, que está vacío! (celda 3 de
#    la lección 0.3: 0 colecciones). Arreglo: `docker rm -f n0_intruso` y `docker compose start qdrant`.
#
# </details>

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. Si la celda 5 falla con "conexión rechazada", ¿qué dos cosas revisas primero?
# 2. ¿Por qué `bge-m3` y `bge-m3:latest` son el mismo modelo?
# 3. ¿Qué diferencia hay entre ejecutar `python archivo.py` y `uv run python archivo.py`?
# 4. `ollama list` muestra el mismo NAME `bge-m3:latest` que hace un mes, pero otro ID. ¿Qué haces?
#
# <details><summary>Respuestas (no mires antes de pensarlo)</summary>
#
# 1. Que Docker Desktop esté abierto (Engine running) y que hayas hecho `docker compose up -d`
#    (comprobar con `docker compose ps`).
# 2. Porque cuando un nombre de modelo no lleva etiqueta, Ollama asume la etiqueta `:latest`.
# 3. `python` puede ser cualquier Python de tu computador; `uv run python` usa siempre el de
#    `.venv`, con las librerías del curso instaladas.
# 4. Otro ID = otro digest = otro archivo de modelo, aunque el nombre sea igual. Los vectores nuevos no
#    son comparables con los guardados: re-indexa tus colecciones.
#
# </details>
