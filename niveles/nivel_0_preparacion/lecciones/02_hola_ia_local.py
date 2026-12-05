# %% [markdown]
# # Lección 0.2 · ¡Hola, IA local!
#
# **Objetivo:** hablar por primera vez con un modelo de lenguaje que corre **en tu computador**,
# primero "a mano" por su API web y luego con la librería `ollama` de Python. Además vas a
# medir a qué velocidad escribe (tokens por segundo).
#
# **Tiempo estimado:** 25 minutos.
#
# **Qué necesitas encendido:** Ollama, con el modelo de lenguaje del curso descargado
# (por defecto `gemma3:4b`; si no lo tienes: `ollama pull gemma3:4b`).
#
# **Antes de empezar, prueba en la terminal (PowerShell):**
#
# ```
# ollama list              # qué modelos tienes descargados
# ollama run gemma3:4b     # chatea en la terminal; escribe /bye para salir
# ollama ps                # qué modelos están cargados en memoria ahora mismo
# ```
#
# Ahora haremos lo mismo, pero desde Python.

# %%
# Celda 1: preparación y comprobación de que Ollama y el modelo están listos.
import json
import sys
import time
import urllib.request

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from comun.config import MODELO_LLM, OLLAMA_URL


def pedir_json(url: str, datos: dict | None = None, timeout: float = 300) -> dict:
    """GET (si datos es None) o POST con JSON a la API de Ollama. Devuelve el JSON como diccionario."""
    cuerpo = json.dumps(datos).encode("utf-8") if datos is not None else None
    peticion = urllib.request.Request(url, data=cuerpo, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(peticion, timeout=timeout) as respuesta:
        return json.loads(respuesta.read().decode("utf-8"))


def con_etiqueta(nombre: str) -> str:
    return nombre if ":" in nombre else f"{nombre}:latest"


MODELO_LISTO = False
try:
    instalados = {con_etiqueta(m["name"]) for m in pedir_json(f"{OLLAMA_URL}/api/tags", timeout=5)["models"]}
    MODELO_LISTO = con_etiqueta(MODELO_LLM) in instalados
    if MODELO_LISTO:
        print(f"✅ Ollama está encendido y el modelo '{MODELO_LLM}' está descargado.")
    else:
        print(f"❌ Ollama responde, pero falta el modelo '{MODELO_LLM}'.")
        print(f"   👉 En PowerShell: ollama pull {MODELO_LLM}   (y vuelve a ejecutar esta lección)")
except Exception as error:
    print(f"❌ Ollama no responde en {OLLAMA_URL}: {error}")
    print("   👉 Abre la aplicación Ollama desde el menú Inicio y vuelve a intentarlo.")

if not MODELO_LISTO:
    print("\n⚠️  Las celdas que usan el modelo se saltarán hasta que lo arregles.")

# %% [markdown]
# ## 1. Hablar con Ollama "a mano" (la API en el puerto 11434)
#
# Por dentro, todo programa que usa Ollama hace lo mismo: envía una **petición HTTP POST** a
# `http://localhost:11434/api/chat` con un JSON que dice qué modelo usar y qué mensaje enviar.
# Ollama contesta con otro JSON. Es como pasar una nota por una ventanilla:
#
# ```
#   Tu código Python                         Ollama (puerto 11434)
#   ───────────────                          ─────────────────────
#   POST /api/chat  {"model": "gemma3:4b",   ──▶  carga el modelo,
#                    "messages": [...]}            piensa y escribe
#                                            ◀──  {"message": {"content": "..."},
#                                                  "eval_count": 42, ...}
# ```
#
# `"stream": False` le pide la respuesta completa de una vez (en vez de palabra por palabra).

# %%
respuesta_cruda = None
if MODELO_LISTO:
    peticion = {
        "model": MODELO_LLM,
        "messages": [{"role": "user", "content": "Saluda en una sola frase corta a alguien que empieza un curso de IA."}],
        "stream": False,
        "options": {"temperature": 0.2},
    }
    inicio = time.perf_counter()
    respuesta_cruda = pedir_json(f"{OLLAMA_URL}/api/chat", peticion)
    segundos = time.perf_counter() - inicio
    print("🤖 El modelo dice:", respuesta_cruda["message"]["content"].strip())
    print(f"⏱️  Tardó {segundos:.1f} s en total (medido desde Python).")
else:
    print("(Celda saltada: falta Ollama o el modelo.)")

# %% [markdown]
# ## 2. ¿Qué más trae la respuesta? Las métricas de Ollama
#
# Además del texto, Ollama devuelve números muy útiles. Los tiempos vienen en **nanosegundos**
# (1 segundo = 1.000.000.000 ns):
#
# | Campo | Qué significa |
# |---|---|
# | `load_duration` | tiempo en cargar el modelo del disco a la memoria (alto solo la primera vez) |
# | `prompt_eval_count` | cuántos *tokens* tenía lo que enviaste |
# | `prompt_eval_duration` | cuánto tardó en **leer** (procesar) esos tokens de entrada |
# | `eval_count` | cuántos *tokens* generó el modelo en su respuesta |
# | `eval_duration` | cuánto tardó en generar esos tokens |
# | `total_duration` | tiempo total de la petición |
#
# Un **token** es un trocito de texto (una palabra corta o parte de una palabra). Lo verás a
# fondo en el nivel 1; por ahora basta con saber que el modelo escribe token a token.
#
# **Velocidad de escritura** = tokens generados ÷ segundos de generación = `eval_count / (eval_duration / 1e9)`.
#
# **Velocidad de lectura** = `prompt_eval_count / (prompt_eval_duration / 1e9)`. Leer es **mucho más
# rápido** que escribir: el modelo procesa todos los tokens de tu mensaje de golpe (en paralelo),
# pero al escribir tiene que sacar los tokens **de uno en uno**, porque cada token depende del
# anterior. En la máquina del curso, gemma3:4b leía unos 390-670 tokens/s y escribía unos 75-105 tokens/s.
# Esto importará en RAG: le darás al modelo **mucho texto para leer** (los trozos de documentos) y
# le pedirás **poco texto escrito**; lo que más se nota en el tiempo de espera es lo que escribe.

# %%
NS_POR_SEGUNDO = 1_000_000_000


def tokens_por_segundo(eval_count: int, eval_duration_ns: int) -> float:
    """Velocidad de escritura del modelo."""
    if eval_duration_ns <= 0:
        return 0.0
    return eval_count / (eval_duration_ns / NS_POR_SEGUNDO)


if respuesta_cruda:
    r = respuesta_cruda
    print("Campos que trae la respuesta:", ", ".join(sorted(r.keys())))
    print(f"   Carga del modelo   (load_duration):  {r.get('load_duration', 0) / NS_POR_SEGUNDO:.2f} s")
    print(f"   Tokens de entrada  (prompt_eval_count): {r.get('prompt_eval_count', 0)}")
    print(f"   Tiempo leyéndolos  (prompt_eval_duration): {r.get('prompt_eval_duration', 0) / NS_POR_SEGUNDO:.3f} s")
    print(f"   Tokens generados   (eval_count):     {r['eval_count']}")
    print(f"   Tiempo generando   (eval_duration):  {r['eval_duration'] / NS_POR_SEGUNDO:.2f} s")
    print(f"   Tiempo total       (total_duration): {r['total_duration'] / NS_POR_SEGUNDO:.2f} s")
    print(f"🚀 Velocidad de escritura: {tokens_por_segundo(r['eval_count'], r['eval_duration']):.1f} tokens/s")
    lectura = tokens_por_segundo(r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 0))
    if lectura:
        veces = lectura / max(tokens_por_segundo(r["eval_count"], r["eval_duration"]), 1e-9)
        print(f"📖 Velocidad de lectura:   {lectura:.1f} tokens/s  (≈ {veces:.0f} veces más rápido que escribir)")
    else:
        print("📖 Velocidad de lectura: Ollama reutilizó el prompt de una llamada anterior (prompt_eval_duration = 0).")

    # total_duration es lo que Ollama tardó POR DENTRO; `segundos` (celda anterior) lo medimos desde
    # Python e incluye además el viaje de ida y vuelta por la "ventanilla". Normalmente casi coinciden.
    diferencia = segundos - r["total_duration"] / NS_POR_SEGUNDO
    print(f"\nDesde Python medimos {segundos:.2f} s; Ollama dice que trabajó {r['total_duration'] / NS_POR_SEGUNDO:.2f} s.")
    if diferencia > 1.5:
        print(f"⚠️  Se perdieron {diferencia:.1f} s antes de llegar a Ollama. Causa típica en Windows: 'localhost'")
        print("   tiene dos direcciones (::1 e 127.0.0.1); Python prueba primero ::1, Ollama solo escucha en")
        print("   127.0.0.1 y Windows tarda ~2 s en rendirse. Arreglo: en tu .env pon")
        print("   OLLAMA_URL=http://127.0.0.1:11434  (está en la tabla de problemas del README).")
    else:
        print("👍 Casi no se pierde tiempo en el viaje: la conexión con Ollama va bien.")

# Un ejemplo con números inventados, para que veas la cuenta:
print("Ejemplo: 240 tokens en 4.000.000.000 ns →", tokens_por_segundo(240, 4_000_000_000), "tokens/s")

# %% [markdown]
# ## 3. Lo mismo, pero cómodo: la librería `ollama`
#
# Escribir peticiones HTTP a mano está bien para entender qué pasa por dentro, pero en el día a
# día usamos la librería oficial `ollama`, que hace lo mismo con menos código.
#
# Fíjate en que **nunca escribimos el nombre del modelo a fuego**: usamos `MODELO_LLM`, que sale
# de `comun.config` (y de tu `.env`). Así, si mañana cambias de modelo, no tocas el código.
#
# Fíjate en `load_duration`: si en la primera llamada el modelo tuvo que cargarse, ahora ya está
# en memoria y la carga será casi 0. (Si ya estaba cargado desde antes, ambas serán casi 0.)

# %%
if MODELO_LISTO:
    import ollama

    cliente = ollama.Client(host=OLLAMA_URL)
    r2 = cliente.chat(
        model=MODELO_LLM,
        messages=[{"role": "user", "content": "¿Cuánto es 7 por 8? Responde solo con el número."}],
        options={"temperature": 0},
    )
    print("🤖 7 × 8 =", r2.message.content.strip())
    carga_1 = respuesta_cruda.get("load_duration", 0) / NS_POR_SEGUNDO
    carga_2 = r2.load_duration / NS_POR_SEGUNDO
    print(f"   Carga del modelo: {carga_1:.2f} s en la 1.ª llamada · {carga_2:.2f} s en esta")
    if carga_2 > 0.5:
        print("   👉 Esta vez también tuvo que cargarlo: Ollama lo sacó de la memoria entre las dos llamadas")
        print("      (pasa si otro programa cargó otro modelo y no cabían juntos en la GPU). Mira `ollama ps`.")
    elif carga_1 > 0.5:
        print("   👉 La primera llamada pagó la carga del modelo; esta ya lo encontró en memoria.")
    else:
        print("   👉 El modelo ya estaba en memoria desde antes (se usó hace poco), por eso ambas cargas son ~0.")
        print("      Para ver la diferencia, mira el punto 1 de 🧪 Experimenta al final.")
    print(f"🚀 Velocidad: {tokens_por_segundo(r2.eval_count, r2.eval_duration):.1f} tokens/s")

# %% [markdown]
# ## 4. ¿Dónde está el modelo ahora? (`ollama ps` desde Python)
#
# Tras usar un modelo, Ollama lo deja **cargado en memoria** unos minutos para que la siguiente
# pregunta sea rápida. `GET /api/ps` muestra qué hay cargado y cuánto ocupa en la memoria de la
# tarjeta gráfica (VRAM). Si `size_vram` es igual a `size`, el modelo está 100 % en la GPU: ¡bien!
#
# Esos "unos minutos" tienen nombre: el parámetro **`keep_alive`** ("mantener vivo"). Por defecto
# vale **5 minutos**: si en 5 minutos nadie usa el modelo, Ollama lo saca de la memoria y la próxima
# llamada vuelve a pagar la carga. Puedes cambiarlo en cada petición (`keep_alive="30m"`,
# `keep_alive=0` para soltarlo en cuanto termine, `keep_alive=-1` para no soltarlo nunca).
# La columna `expires_at` de `/api/ps` (y `UNTIL` en `ollama ps`) dice cuándo se soltará.

# %%
if MODELO_LISTO:
    for m in pedir_json(f"{OLLAMA_URL}/api/ps", timeout=5)["models"]:
        tamano_gb = m["size"] / 1e9
        en_gpu = 100 * m.get("size_vram", 0) / m["size"] if m["size"] else 0
        hasta = m.get("expires_at", "")[11:19]  # solo la hora: '2026-11-26T00:24:10...' -> '00:24:10'
        print(f"   🧠 {m['name']:<28} {tamano_gb:5.1f} GB  ·  {en_gpu:3.0f} % en GPU  ·  se suelta a las {hasta}")

# %% [markdown]
# ## 5. Un adelanto de por qué existe este curso
#
# Vamos a preguntarle algo de **Nébula Café**, la cafetería ficticia de nuestros documentos.
# El manual interno (`datos/documentos/maquina_vesta_3000.md`) dice:
#
# > **E-47**: Fallo del caudalímetro del grupo 2. Puedes seguir trabajando solo con el grupo 1
# > y debes llamar al servicio técnico.
#
# El modelo nunca leyó ese manual. ¿Qué crees que va a contestar?

# %%
if MODELO_LISTO:
    from comun import preguntar

    pregunta = "¿Qué significa el código de error E-47 en la máquina espresso Vesta 3000 de Nébula Café? Responde en dos frases."
    respuesta = preguntar(pregunta, temperatura=0)
    print("❓", pregunta)
    print("🤖", respuesta.strip())
    print()
    if "caudal" in respuesta.lower():
        print("😮 ¡Mencionó el caudalímetro! Quizá tuvo suerte; prueba con otra pregunta del manual.")
    else:
        print("👀 El manual dice 'fallo del caudalímetro del grupo 2'. El modelo no lo sabía:")
        print("   respondió algo que *suena* bien, pero no es la información de Nébula Café.")
    print("   En el curso construirás un sistema que primero busca en los documentos y luego responde.")

# %% [markdown]
# ## 6. El otro modelo: un embedding por tres caminos (y ninguno es magia)
#
# El modelo de embeddings (`bge-m3`) no escribe frases: convierte un texto en una **lista de números**
# (un *vector*). Lo entenderás a fondo en el nivel 2; hoy solo queremos ver que **no hay caja negra**:
# pedir un embedding es, otra vez, mandar un JSON a la ventanilla 11434.
#
# Lo pediremos de tres formas, de la más "a mano" a la más cómoda:
#
# ```
#   1. urllib (JSON a mano)  ── POST /api/embed {"model": ..., "input": [...]} ──┐
#   2. librería ollama       ── cliente.embed(model=..., input=[...]) ───────────┼──▶ Ollama :11434
#   3. comun.embed([...])    ── por dentro llama a la librería ollama ───────────┘
# ```
#
# Si las tres capas son solo envoltorios de la misma petición, los tres vectores deben salir
# **idénticos**. Lo comprobamos con `np.allclose` (¿todos los números son iguales, salvo diferencias
# minúsculas de redondeo?).

# %%
import numpy as np

from comun.config import DIR_SALIDAS, MODELO_EMBEDDINGS

EMBED_LISTO = False
try:
    EMBED_LISTO = con_etiqueta(MODELO_EMBEDDINGS) in {
        con_etiqueta(m["name"]) for m in pedir_json(f"{OLLAMA_URL}/api/tags", timeout=5)["models"]
    }
except Exception:
    pass
if not EMBED_LISTO:
    print(f"(Celdas de embeddings saltadas: falta Ollama o el modelo '{MODELO_EMBEDDINGS}'. "
          f"Arreglo: ollama pull {MODELO_EMBEDDINGS})")
else:
    import ollama

    import comun

    FRASE = "La Vesta 3000 muestra el error E-47"
    # 1) A mano: construimos el JSON nosotros y leemos el JSON de vuelta
    crudo = pedir_json(f"{OLLAMA_URL}/api/embed", {"model": MODELO_EMBEDDINGS, "input": [FRASE]})
    v_urllib = np.array(crudo["embeddings"][0], dtype=np.float32)
    # 2) Con la librería oficial
    v_lib = np.array(ollama.Client(host=OLLAMA_URL).embed(model=MODELO_EMBEDDINGS, input=[FRASE]).embeddings[0],
                     dtype=np.float32)
    # 3) Con la librería del curso (devuelve una matriz (n_textos, dimensiones): tomamos la fila 0)
    v_comun = comun.embed([FRASE])[0]

    print("Claves del JSON crudo:", ", ".join(sorted(crudo.keys())))
    print(f"Tamaño de cada vector: urllib {v_urllib.shape} · ollama {v_lib.shape} · comun {v_comun.shape}")
    print("Primeros 5 números (urllib):", np.round(v_urllib[:5], 4))
    print("Primeros 5 números (comun): ", np.round(v_comun[:5], 4))
    print("¿urllib ≈ ollama?", np.allclose(v_urllib, v_lib), "· ¿ollama ≈ comun?", np.allclose(v_lib, v_comun))
    print(f"Mayor diferencia entre urllib y comun: {np.abs(v_urllib - v_comun).max():.2e}")
    print("👉 Tres caminos, el mismo vector: comun.embed es solo una forma cómoda de hacer el POST de arriba.")

# %% [markdown]
# ## 7. ¿Cuánto tarda un embedding? Calentamiento, repeticiones y mediana
#
# "¿Cuánto tarda?" parece fácil: mides una vez y listo. **Error.** Una sola medición puede engañarte:
#
# - **Calentamiento:** la 1.ª llamada paga extras (cargar el modelo, abrir la conexión). No representa
#   el uso normal.
# - **Ruido:** tu PC hace otras cosas (antivirus, otro programa usando la GPU…). Alguna llamada saldrá
#   lenta por pura mala suerte.
#
# Por eso se mide **muchas veces** y se resume con la **mediana** (el valor del medio al ordenarlas):
# una sola llamada rarísima de 6 s **arrastra la media** hacia arriba, pero casi no mueve la mediana.
# También se mira el **p95** (el 95 % de las llamadas tardan menos que esto): "lo malo que puede ponerse".
#
# La celda saca el modelo de la memoria (`keep_alive=0`), hace **20 embeddings de la misma frase** y
# dibuja el tiempo de cada uno. Predicción: la 1.ª barra sobresale.

# %%
import matplotlib.pyplot as plt

EMPEZAR_EN_FRIO = True  # pon False para medir con el modelo ya cargado

if EMBED_LISTO:
    cliente_emb = ollama.Client(host=OLLAMA_URL)
    if EMPEZAR_EN_FRIO:
        cliente_emb.embed(model=MODELO_EMBEDDINGS, input=[], keep_alive=0)  # "suéltalo ya"
        for _ in range(40):  # esperamos (máx. 10 s) a que desaparezca de /api/ps
            if not any(m["name"] == con_etiqueta(MODELO_EMBEDDINGS) for m in pedir_json(f"{OLLAMA_URL}/api/ps")["models"]):
                break
            time.sleep(0.25)
    tiempos_ms = []
    for _ in range(20):
        t0 = time.perf_counter()
        cliente_emb.embed(model=MODELO_EMBEDDINGS, input=[FRASE])
        tiempos_ms.append((time.perf_counter() - t0) * 1000)
    t = np.array(tiempos_ms)
    print("Tiempos (ms):", np.round(t, 1))
    print(f"   Media con la 1.ª corrida:  {t.mean():8.1f} ms")
    print(f"   Media SIN la 1.ª corrida:  {t[1:].mean():8.1f} ms")
    print(f"   Mediana:                   {np.median(t):8.1f} ms   ← lo que informamos")
    print(f"   p95:                       {np.percentile(t, 95):8.1f} ms")
    if t[0] > 3 * np.median(t[1:]):
        print(f"👉 La 1.ª llamada tardó {t[0] / np.median(t[1:]):.0f} veces la mediana: eso es el calentamiento.")
    else:
        print("👉 La 1.ª no sobresale: el modelo ya estaba cargado (otro programa lo volvió a cargar, o pusiste False).")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    colores = ["tab:red"] + ["tab:blue"] * (len(t) - 1)
    ax.bar(range(1, len(t) + 1), t, color=colores)
    ax.axhline(np.median(t), color="black", linestyle="--", label=f"mediana = {np.median(t):.0f} ms")
    ax.set_yscale("log")  # escala logarítmica: así se ven a la vez la barra gigante y las pequeñas
    ax.set_xlabel("n.º de llamada (misma frase)")
    ax.set_ylabel("ms (escala log)")
    ax.set_title(f"20 embeddings con {MODELO_EMBEDDINGS}: la 1.ª (roja) paga el calentamiento")
    ax.legend()
    fig.tight_layout()
    DIR_SALIDAS.mkdir(exist_ok=True)
    fig.savefig(DIR_SALIDAS / "n0_tiempos_embed.png", dpi=120)
    plt.show()

# %% [markdown]
# ## 🔎 Profundizar (opcional): frío frente a caliente, y `keep_alive`
#
# *Puedes saltarte este bloque: el camino principal sigue en 🧪 Experimenta.*
#
# **Si haces esto → pasa esto:**
#
# | Haces… | Ollama… | `load_duration` (medido en la máquina del curso) |
# |---|---|---|
# | 1.ª llamada tras `ollama stop` (**en frío**) | lee el modelo del disco y lo sube a la VRAM | bge-m3: 3,7-14 s · gemma3:4b: 6-15 s |
# | 2.ª llamada enseguida (**en caliente**) | lo encuentra ya cargado | ~0,003 s en los dos |
# | llamada con `keep_alive=0` | lo suelta en cuanto responde | `/api/ps` deja de listarlo en < 3 s |
# | llamada con `keep_alive="30m"` | lo deja cargado 30 min | `expires_at` = ahora + 30 min |
#
# (Las cifras en frío varían tanto porque, si otros programas están usando Ollama, la carga espera turno.)
#
# **Moraleja para RAG:** cuando tu asistente tarde 15 s en la **primera** pregunta del día, **no es culpa
# de Qdrant** (Qdrant responde en milisegundos). Es Ollama cargando bge-m3 y gemma3:4b en frío. La segunda
# pregunta irá rápida. Por eso, al medir velocidades en los niveles siguientes, siempre haremos una
# llamada de calentamiento antes.
#
# Pon `MEDIR_FRIO_CALIENTE = True` y ejecuta (tarda ~30-60 s; saca los modelos de la memoria).

# %%
MEDIR_FRIO_CALIENTE = False


def esta_cargado(modelo: str) -> bool:
    return any(m["name"] == con_etiqueta(modelo) for m in pedir_json(f"{OLLAMA_URL}/api/ps")["models"])


def soltar(modelo: str, es_embedder: bool) -> None:
    """Saca el modelo de la memoria (como `ollama stop`) y espera a que desaparezca de /api/ps."""
    if es_embedder:
        pedir_json(f"{OLLAMA_URL}/api/embed", {"model": modelo, "input": [], "keep_alive": 0})
    else:
        pedir_json(f"{OLLAMA_URL}/api/generate", {"model": modelo, "keep_alive": 0})
    for _ in range(40):
        if not esta_cargado(modelo):
            return
        time.sleep(0.25)


def llamar(modelo: str, es_embedder: bool, keep_alive=None) -> dict:
    datos = {"model": modelo}
    if es_embedder:
        datos["input"] = ["Hola, Nébula Café"]
    else:
        datos.update(prompt="Di hola.", stream=False, options={"temperature": 0, "num_predict": 5})
    if keep_alive is not None:
        datos["keep_alive"] = keep_alive
    return pedir_json(f"{OLLAMA_URL}/api/embed" if es_embedder else f"{OLLAMA_URL}/api/generate", datos)


if MEDIR_FRIO_CALIENTE and MODELO_LISTO and EMBED_LISTO:
    filas = []
    for modelo, es_emb in [(MODELO_EMBEDDINGS, True), (MODELO_LLM, False)]:
        soltar(modelo, es_emb)
        frio = llamar(modelo, es_emb)["load_duration"] / NS_POR_SEGUNDO
        caliente = llamar(modelo, es_emb)["load_duration"] / NS_POR_SEGUNDO
        filas.append((modelo, frio, caliente))
        print(f"   {modelo:<14} frío: {frio:6.2f} s · caliente: {caliente:6.3f} s")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(filas))
    ax.bar(x - 0.2, [f for _, f, _ in filas], width=0.4, label="en frío (1.ª llamada)", color="tab:red")
    ax.bar(x + 0.2, [c for _, _, c in filas], width=0.4, label="en caliente (2.ª)", color="tab:blue")
    ax.set_xticks(x, [m for m, _, _ in filas])
    ax.set_ylabel("load_duration (s)")
    ax.set_title("Cargar el modelo: frío frente a caliente")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIR_SALIDAS / "n0_frio_caliente.png", dpi=120)
    plt.show()

    # keep_alive: 0 frente a "30m", mirando /api/ps entre llamadas
    llamar(MODELO_EMBEDDINGS, True, keep_alive=0)
    for _ in range(20):
        if not esta_cargado(MODELO_EMBEDDINGS):
            break
        time.sleep(0.25)
    print(f"\nTras keep_alive=0    → ¿sigue en /api/ps? {esta_cargado(MODELO_EMBEDDINGS)}  (esperado: False)")
    llamar(MODELO_EMBEDDINGS, True, keep_alive="30m")
    hasta = [m["expires_at"][11:19] for m in pedir_json(f"{OLLAMA_URL}/api/ps")["models"]
             if m["name"] == con_etiqueta(MODELO_EMBEDDINGS)]
    print(f"Tras keep_alive=30m  → se soltará a las {hasta[0] if hasta else '?'} "
          f"(ahora son las {time.strftime('%H:%M:%S')}; esperado: dentro de 30 min)")
    print("   Si ves True arriba o 5 min aquí, otro programa (el laboratorio, otra lección…) acaba de usar el")
    print("   mismo modelo pidiendo su propio keep_alive: manda la última llamada que lo indica.")
    llamar(MODELO_EMBEDDINGS, True, keep_alive="5m")  # lo dejamos como estaba (5 min)
    print("(Restaurado keep_alive a 5 min.)")
elif MEDIR_FRIO_CALIENTE:
    print("(Hace falta Ollama con los dos modelos del curso.)")
else:
    print("🔎 Bloque opcional desactivado: pon MEDIR_FRIO_CALIENTE = True para medir frío frente a caliente.")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. **Primera vs. segunda llamada:** en la terminal ejecuta `ollama stop gemma3:4b` (saca el modelo
#    de la memoria; `ollama ps` ya no lo mostrará). Ahora ejecuta las celdas de los puntos 1 y 2:
#    `load_duration` será de varios segundos. Ejecútalas otra vez: ¿cuánto vale ahora?
#    (Sin `ollama stop`, Ollama descarga el modelo solo tras unos 5 minutos sin usarlo.)
# 2. **Otro modelo:** si tienes otro modelo descargado (mira `ollama list`), cambia `MODELO_LLM`
#    en tu `.env`, reinicia el kernel y compara los tokens por segundo.
# 3. **Respuestas largas:** pide "Explica en 10 frases qué es un espresso" y mira si cambia la
#    velocidad (tokens/s) o solo el tiempo total.
# 4. **Mira la GPU:** abre el Administrador de tareas → Rendimiento → GPU mientras el modelo
#    escribe una respuesta larga.
# 5. **El mismo embedding desde PowerShell, sin Python:**
#
#    ```
#    $r = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:11434/api/embed `
#         -ContentType "application/json" -Body '{"model": "bge-m3", "input": ["hola"]}'
#    $r.embeddings[0].Count          # 1024 números
#    $r.embeddings[0][0..4]          # los 5 primeros
#    ```
#
#    Es exactamente el POST de la sección 6. Ahora cambia el puerto a **11435** (donde no escucha nadie):
#    verás `No es posible conectar con el servidor remoto` (en Python: `ConnectionRefusedError` /
#    `[WinError 10061]`, "conexión rechazada"). Ese es el mensaje de "Ollama está apagado o la URL está mal".
# 6. **Sin internet (la prueba de fuego de "local"):** desactiva el wifi (o desconecta el cable) y vuelve
#    a ejecutar las secciones 1, 2 y 6. Todo funciona: ni la pregunta, ni tus documentos, ni el vector
#    salen de tu PC. Mira los tiempos: un embedding en caliente tarda ~15-25 ms y un saludo corto de
#    gemma3:4b menos de 1 s, **sin red de por medio**. (Con un servicio en la nube, solo el viaje de ida y
#    vuelta por internet ya suele costar decenas o cientos de ms, y sin wifi no funcionaría.)
#    Vuelve a conectar el wifi al terminar.

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. ¿En qué unidad vienen `eval_duration` y `load_duration`, y cómo los pasas a segundos?
# 2. ¿Por qué la primera llamada a un modelo suele tardar más que las siguientes?
# 3. ¿Por qué el modelo no sabe qué es el error E-47 de Nébula Café?
# 4. ¿Por qué informamos la mediana de 20 mediciones y no el tiempo de una sola llamada?
#
# <details><summary>Respuestas (no mires antes de pensarlo)</summary>
#
# 1. En nanosegundos; se dividen entre 1.000.000.000 (1e9).
# 2. Porque Ollama tiene que cargar el modelo del disco a la memoria (`load_duration`); después
#    lo deja cargado un rato.
# 3. Porque Nébula Café es ficticia y sus documentos internos nunca formaron parte de lo que
#    el modelo aprendió. Hay que dárselos: eso es lo que hace un sistema RAG.
# 4. Porque una sola medición puede ser la del calentamiento (carga del modelo) o una con ruido (otro
#    programa usando la GPU). La mediana de muchas repeticiones no se deja arrastrar por esos casos raros.
#
# </details>
