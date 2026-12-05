# %% [markdown]
# # Lección 0.4 · ¿Cuánto pesa? Vectores, modelos y memoria
#
# **Objetivo:** perderle el miedo a los números de memoria: cuántos bytes ocupa un vector, por qué un
# archivo de 4.096.000 bytes aparece como "4.000 KB" en un sitio y "4.096 KB" en otro, y de dónde salen
# las 1024 dimensiones de `bge-m3`.
#
# **Tiempo estimado:** 20 minutos (+ 20 si haces los bloques 🔎 Profundizar).
#
# **Qué necesitas encendido:** Ollama con `bge-m3` (la sección 1 funciona incluso sin Ollama).
#
# **Camino principal:** secciones 1 y 2. Los bloques **🔎 Profundizar** son opcionales: los puedes
# dejar para cuando quieras saber más.

# %%
# Celda 1: preparación.
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from comun.config import DIR_SALIDAS, MODELO_EMBEDDINGS, OLLAMA_URL


def pedir_json(ruta: str, datos: dict | None = None, timeout: float = 600) -> dict:
    """GET (sin datos) o POST con JSON a la API de Ollama."""
    cuerpo = json.dumps(datos).encode("utf-8") if datos is not None else None
    pet = urllib.request.Request(f"{OLLAMA_URL}{ruta}", data=cuerpo, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(pet, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def con_etiqueta(nombre: str) -> str:
    return nombre if ":" in nombre else f"{nombre}:latest"


def es(numero: float, decimales: int = 0) -> str:
    """Formato español: 4096128.5 -> '4.096.128,5' (punto para miles, coma para decimales)."""
    return f"{numero:,.{decimales}f}".replace(",", "X").replace(".", ",").replace("X", ".")


try:
    INSTALADOS = {con_etiqueta(m["name"]): m for m in pedir_json("/api/tags")["models"]}
    print("✅ Ollama responde. Modelos:", ", ".join(INSTALADOS))
except Exception as error:
    INSTALADOS = {}
    print(f"❌ Ollama no responde en {OLLAMA_URL} ({error}). Las secciones con modelos se saltarán.")

EMBED_LISTO = con_etiqueta(MODELO_EMBEDDINGS) in INSTALADOS

# %% [markdown]
# ## 1. Bits, bytes, KB y KiB (y la trampa de Windows)
#
# - Un **bit** es un 0 o un 1. Un **byte** (B) son 8 bits.
# - Un número decimal como `0.0536` se guarda en **`float32`**: 32 bits = **4 bytes**.
# - Un vector de `bge-m3` tiene 1024 números → **1024 × 4 = 4096 bytes**.
#   Uno de `nomic-embed-text` tiene 768 → **768 × 4 = 3072 bytes**.
#
# Ahora la trampa. Hay **dos** formas de contar "kilos" de bytes:
#
# | Nombre | Vale | Quién lo usa |
# |---|---|---|
# | **KB** (kilobyte) | 1000 bytes | el sistema internacional, discos duros, Linux, macOS |
# | **KiB** (kibibyte) | 1024 bytes | la informática "clásica" (potencias de 2) |
# | MB / MiB | 1000² / 1024² bytes | igual, un escalón más arriba |
# | GB / GiB | 1000³ / 1024³ bytes | `ollama list` usa GB (de 1000); `docker stats` usa MiB/GiB |
#
# **Windows** cuenta en KiB… pero lo escribe **"KB"**. Por eso el Explorador muestra un archivo de
# 4.096.000 bytes como unos "4.000 KB" (son 4.000 KiB), y Linux lo mostraría como 4.096 kB.
# Ninguno miente: cada uno usa otra unidad con un nombre parecido.
#
# ```
#   1 vector bge-m3 = 1024 números × 4 bytes = 4096 B  = 4,096 KB = 4 KiB (exactos)
#   1000 vectores   = 4.096.000 B                     = 4096 KB  = 4000 KiB
# ```

# %%
print("Bytes de un float32:", np.dtype(np.float32).itemsize)
for nombre, dims in [("bge-m3", 1024), ("nomic-embed-text", 768), ("all-minilm", 384)]:
    print(f"   Un vector de {nombre:<17} {dims:>4} × 4 = {dims * 4:>5} bytes")

if EMBED_LISTO:
    import comun

    v = comun.embed(["Un espresso doble, por favor"])[0]
    print(f"\nVector REAL de {MODELO_EMBEDDINGS}: {v.shape[0]} números, dtype {v.dtype}, v.nbytes = {v.nbytes} bytes")

# %% [markdown]
# ### Comprobación: guardar 1000 vectores en disco y pesarlos
#
# `np.save` guarda una matriz de numpy en un archivo `.npy`. Guardamos 1000 vectores de 1024 y 1000 de
# 768 y comparamos el tamaño real (`os.path.getsize`) con la cuenta a mano. Los valores no importan
# (cada `float32` ocupa 4 bytes valga lo que valga), así que usamos números aleatorios.
#
# Predicción antes de ejecutar: ¿saldrá exactamente 4.096.000 bytes?

# %%
carpeta = Path(tempfile.mkdtemp())
for dims in (1024, 768):
    matriz = np.random.default_rng(0).random((1000, dims), dtype=np.float32)
    ruta = carpeta / f"vectores_{dims}.npy"
    np.save(ruta, matriz)
    real = os.path.getsize(ruta)
    a_mano = 1000 * dims * 4
    print(f"1000 vectores de {dims}:")
    print(f"   cuenta a mano : 1000 × {dims} × 4 = {es(a_mano):>9} bytes")
    print(f"   en disco      : {es(real):>27} bytes")
    print(f"   diferencia    : {real - a_mano:>27} bytes  ← la cabecera del .npy (forma, dtype…)")
    print(f"   = {es(real / 1000, 3)} KB (de 1000)  ·  {es(real / 1024, 3)} KiB (de 1024, lo que Windows llama 'KB')")
    print(f"   = {es(real / 1000**2, 3)} MB  ·  {es(real / 1024**2, 3)} MiB")
    ruta.unlink()
print("\n👉 El archivo pesa la cuenta a mano + 128 bytes de cabecera, que dicen 'esto es una matriz float32 de 1000×1024'.")
print("   Con 1.000.000 de vectores de 1024 serían ~4,1 GB: por eso el tamaño del vector importará en los niveles 3 y 6.")

# %% [markdown]
# ## 2. ¿De dónde salen las 1024 dimensiones? La ficha del modelo
#
# Cada modelo trae una **ficha técnica**. Míralo en PowerShell:
#
# ```
# ollama show bge-m3
# ollama show nomic-embed-text
# ```
#
# Verás `embedding length 1024` para bge-m3 y `768` para nomic-embed-text. Ese número **lo decidieron
# quienes construyeron el modelo** al diseñarlo y entrenarlo: es un dato del modelo, como el número de
# cilindros de un motor. **Tú no lo eliges al llamarlo:** pidas lo que pidas, bge-m3 calcula 1024 números.
#
# (Ollama tiene un parámetro `dimensions` que parece elegirlo, pero solo **recorta** el vector: se queda
# con los primeros N números y lo re-escala. No fabrica otro vector; y solo funciona bien con modelos
# entrenados para que se pueda recortar. Lo verás en la estación *comparar-modelos* del laboratorio.)
#
# La celda lee la ficha con `POST /api/show` (lo mismo que `ollama show`) y **confirma** que
# `len(comun.embed(["hola"])[0])` coincide con `embedding_length`.

# %%
# Prefijos: NO salen en `ollama show`; vienen de la ficha web de cada modelo (ollama.com / Hugging Face).
PREFIJOS = {
    "bge-m3:latest": "ninguno",
    "nomic-embed-text:latest": "'search_query: ' / 'search_document: '",
    "all-minilm:latest": "ninguno",
    "qwen3-embedding:4b": "instrucción solo en la pregunta",
}
fichas = {}
for modelo in PREFIJOS:
    if modelo not in INSTALADOS:
        print(f"   (saltado: {modelo} no está descargado)")
        continue
    info = pedir_json("/api/show", {"model": modelo})
    mi = info["model_info"]
    arq = mi["general.architecture"]
    fichas[modelo] = {
        "arquitectura": arq,
        "parametros": mi.get("general.parameter_count", 0),
        "embedding_length": mi.get(f"{arq}.embedding_length"),
        "context_length": mi.get(f"{arq}.context_length"),
        "cuantizacion": info["details"]["quantization_level"],
        "licencia": (info.get("license") or mi.get("general.license") or "?").strip().splitlines()[0][:22],
    }

if fichas:
    print(f"{'modelo':<24}{'arquit.':<11}{'parámetros':>12}{'dims':>6}{'contexto':>9}  {'cuant.':<7}{'licencia':<23}prefijos")
    for modelo, f in fichas.items():
        print(f"{modelo:<24}{f['arquitectura']:<11}{f['parametros'] / 1e6:>10.0f} M{f['embedding_length']:>6}"
              f"{f['context_length']:>9}  {f['cuantizacion']:<7}{f['licencia']:<23}{PREFIJOS[modelo]}")

    print("\nConfirmación: ¿la ficha dice la verdad?")
    import comun

    for modelo, f in fichas.items():
        largo = len(comun.embed(["hola"], modelo=modelo)[0])
        marca = "✅" if largo == f["embedding_length"] else "❌"
        print(f"   {marca} {modelo:<24} ficha: {f['embedding_length']:>5} · len(comun.embed(['hola'])[0]) = {largo}")

    if EMBED_LISTO:
        recortado = pedir_json("/api/embed", {"model": MODELO_EMBEDDINGS, "input": ["hola"], "dimensions": 256})
        completo = comun.embed(["hola"])[0]
        a_mano = completo[:256] / np.linalg.norm(completo[:256])
        print(f"\nCon dimensions=256, {MODELO_EMBEDDINGS} devuelve {len(recortado['embeddings'][0])} números; "
              f"¿son los primeros 256 re-escalados? {np.allclose(recortado['embeddings'][0], a_mano, atol=1e-5)}")
        print("👉 El modelo siguió calculando 1024; solo se tiraron los demás. La dimensión es del modelo.")

# %% [markdown]
# ## 🔎 Profundizar (opcional): el modelo en disco y la cuantización de pesos
#
# Un modelo es, sobre todo, una lista enorme de números aprendidos (**parámetros** o **pesos**).
# Su tamaño en disco es casi una multiplicación:
#
# ```
#   tamaño ≈ n.º de parámetros × bytes por peso
# ```
#
# Los bytes por peso dependen de la **cuantización** (con cuánta precisión se guarda cada peso):
#
# | Cuantización | Bytes por peso | Quién la usa aquí |
# |---|---|---|
# | F16 (16 bits) | 2 | bge-m3, nomic-embed-text, all-minilm |
# | Q4_K_M (≈ 4,5-5 bits) | ≈ 0,5-0,6 | gemma3:4b, llama3.1:8b, qwen3-embedding:4b |
#
# Míralo tú con `ollama list` (columna SIZE) y `ollama show <modelo>` (parameters, quantization).
# La celda hace la tabla completa: estimación, tamaño real, bytes por peso reales y memoria en la
# GPU según `/api/ps` (solo si el modelo está cargado ahora).
#
# **Ojo, no confundir:** esto es **cuantizar los pesos del modelo** (el archivo que descarga Ollama).
# Más adelante verás **cuantizar los vectores en Qdrant** (guardar cada número del vector con menos
# bytes para que la colección ocupe menos). Mismo verbo, cosas distintas: uno afecta a cómo *piensa*
# el modelo; el otro, a cómo *guardas* sus resultados.

# %%
BYTES_POR_PESO = {"F16": 2.0, "Q4_K_M": 0.6, "Q8_0": 1.06}
cargados = {}
try:
    cargados = {m["name"]: m for m in pedir_json("/api/ps")["models"]}
except Exception:
    pass

print(f"{'modelo':<24}{'parámetros':>12}  {'cuant.':<7}{'estimado':>10}{'en disco':>10}{'B/peso':>8}{'en GPU (ps)':>13}")
for modelo in ["bge-m3:latest", "nomic-embed-text:latest", "gemma3:4b", "llama3.1:8b"]:
    if modelo not in INSTALADOS:
        print(f"{modelo:<24}  (no descargado: se salta)")
        continue
    info = pedir_json("/api/show", {"model": modelo})
    n = info["model_info"].get("general.parameter_count", 0)
    cuant = info["details"]["quantization_level"]
    estimado = n * BYTES_POR_PESO.get(cuant, 1.0)
    disco = INSTALADOS[modelo]["size"]
    gpu = f"{cargados[modelo]['size_vram'] / 1e9:.2f} GB" if modelo in cargados else "no cargado"
    print(f"{modelo:<24}{n / 1e9:>10.2f} B  {cuant:<7}{estimado / 1e9:>8.2f} GB{disco / 1e9:>8.2f} GB"
          f"{disco / n:>8.2f}{gpu:>13}")

print("""
Cómo leerla (B = miles de millones de parámetros):
 • F16 → ~2 bytes por peso: la estimación casi clava el tamaño real.
 • Q4_K_M → ~0,6 bytes por peso en llama3.1:8b. gemma3:4b sale más alto porque su archivo incluye además
   un 'proyector' de visión de 420 M de parámetros guardado en F16 (≈ 0,84 GB).
 • En GPU puede ocupar MÁS que en disco (se suma la memoria de trabajo para el contexto, la 'KV cache')
   o MENOS (bge-m3: su tabla de vocabulario, 250.002 tokens × 1024 × 2 B ≈ 0,51 GB, se queda en la RAM).""")

# %% [markdown]
# ## 🔎 Profundizar (opcional): GPU frente a CPU
#
# ¿Cuánto ayuda la tarjeta gráfica? Ollama acepta la opción **`num_gpu`**: cuántas *capas* del modelo
# subir a la GPU. Sin indicarla, sube todas las que quepan. Con `num_gpu=0`, todo corre en la CPU.
# Si un modelo **no cabe** entero en la VRAM, Ollama lo reparte: unas capas en la GPU y otras en la CPU,
# y `ollama ps` lo muestra en la columna PROCESSOR (por ejemplo `48%/52% CPU/GPU`). Va, pero mucho más lento.
#
# Medido en la máquina del curso (Ryzen 5 7600X + Radeon RX 9060 XT de 16 GB), dos rondas:
#
# | Modelo | Mide | GPU (por defecto) | Mitad y mitad (`num_gpu=16`) | Solo CPU (`num_gpu=0`) |
# |---|---|---|---|---|
# | gemma3:4b | escribir (tokens/s) | 75-86 | — | 19-21 (≈ 4 veces más lento) |
# | gemma3:4b | leer el prompt (tokens/s) | ~390 | — | ~98 |
# | llama3.1:8b | escribir (tokens/s) | 54-58 | 16,7 (`ollama ps`: 50 % GPU) | 10-12 (≈ 5 veces más lento) |
# | bge-m3 | textos/s (lotes de 32 frases) | 62-89 | — | 31-33 (2-3 veces más lento) |
#
# Pon `MEDIR_CPU_GPU = True` para medirlo en tu PC (tarda 1-3 min: recarga cada modelo dos veces).
# Al final suelta los modelos para que la próxima llamada los vuelva a cargar en la GPU (si no, se
# quedarían en la CPU y todo iría lento hasta que caduque su `keep_alive`).

# %%
MEDIR_CPU_GPU = False


def porcentaje_gpu(modelo: str) -> str:
    for m in pedir_json("/api/ps")["models"]:
        if m["name"] == modelo and m["size"]:
            return f"{100 * m.get('size_vram', 0) / m['size']:.0f} %"
    return "?"


if MEDIR_CPU_GPU and INSTALADOS:
    PROMPT = "Explica en 5 frases qué es un espresso."
    filas = []
    for modelo in ["gemma3:4b", "llama3.1:8b"]:
        if modelo not in INSTALADOS:
            print(f"(saltado: {modelo} no está descargado)")
            continue
        for etiqueta, extra in [("GPU", {}), ("CPU", {"num_gpu": 0})]:
            opciones = {"temperature": 0, "num_predict": 80, **extra}
            pedir_json("/api/generate", {"model": modelo, "prompt": "hola", "stream": False,
                                         "options": {**opciones, "num_predict": 2}})  # calentamiento
            r = pedir_json("/api/generate", {"model": modelo, "prompt": PROMPT, "stream": False, "options": opciones})
            filas.append((modelo, etiqueta, porcentaje_gpu(modelo),
                          f"{r['eval_count'] / (r['eval_duration'] / 1e9):.1f} tokens/s escribiendo"))
        pedir_json("/api/generate", {"model": modelo, "keep_alive": 0})  # soltarlo
    if EMBED_LISTO:
        textos = [f"Frase {i} sobre la carta de Nébula Café y su espresso." for i in range(32)]
        for etiqueta, extra in [("GPU", {}), ("CPU", {"num_gpu": 0})]:
            pedir_json("/api/embed", {"model": MODELO_EMBEDDINGS, "input": textos[:1], "options": extra})
            mejores = []
            for _ in range(3):
                t0 = time.perf_counter()
                pedir_json("/api/embed", {"model": MODELO_EMBEDDINGS, "input": textos, "options": extra})
                mejores.append(time.perf_counter() - t0)
            filas.append((MODELO_EMBEDDINGS, etiqueta, porcentaje_gpu(con_etiqueta(MODELO_EMBEDDINGS)),
                          f"{len(textos) / min(mejores):.1f} textos/s"))
            pedir_json("/api/embed", {"model": MODELO_EMBEDDINGS, "input": [], "keep_alive": 0})  # soltarlo
    print(f"{'modelo':<14}{'dónde':<6}{'% en GPU':>9}   velocidad")
    for modelo, donde, pct, vel in filas:
        print(f"{modelo:<14}{donde:<6}{pct:>9}   {vel}")
    print("\n👉 Misma pregunta, mismo modelo: solo cambia DÓNDE se hacen las cuentas.")
elif MEDIR_CPU_GPU:
    print("(Hace falta Ollama encendido.)")
else:
    print("🔎 Bloque opcional desactivado: pon MEDIR_CPU_GPU = True para medir GPU frente a CPU.")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. **Cambia la cuenta:** en la celda de `np.save`, guarda 1000 vectores en `float64` (`dtype=np.float64`).
#    Predice el tamaño antes de ejecutar (pista: 64 bits = 8 bytes). ¿Cambia la cabecera?
# 2. **Compara con el Explorador:** guarda el archivo en `salidas/` en vez de en una carpeta temporal
#    (`ruta = DIR_SALIDAS / "vectores_1024.npy"` y quita el `ruta.unlink()`), y mira su tamaño en el
#    Explorador de Windows (vista Detalles) y en *Propiedades*. ¿Ves los KiB llamados "KB"?
# 3. **La ficha de un LLM:** ejecuta `ollama show gemma3:4b`. También dice `embedding length 2560`, pero
#    gemma3 no es un modelo de embeddings: ahí significa el "ancho" interno con el que piensa, no un vector
#    que vayas a guardar en Qdrant. Por eso el curso usa un modelo especializado (bge-m3) para buscar.
# 4. **Mira `ollama ps`** en la terminal justo después de ejecutar la celda de la ficha: ¿qué modelos de
#    embeddings quedaron cargados, y cuánto ocupa cada uno?

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. ¿Cuántos bytes ocupa un vector `float32` de 768 dimensiones? ¿Y 1000 de ellos guardados con `np.save`?
# 2. Un archivo pesa 3.072.000 bytes. ¿Cuántos KB dice Linux y cuántos "KB" dice Windows?
# 3. ¿Puedes pedirle a bge-m3 que "piense" vectores de 2048 dimensiones? ¿Por qué?
#
# <details><summary>Respuestas (no mires antes de pensarlo)</summary>
#
# 1. 768 × 4 = 3072 bytes. 1000 vectores: 3.072.000 bytes + 128 de cabecera = 3.072.128 bytes.
# 2. Linux: 3.072 kB (de 1000). Windows: 3.000 "KB", que en realidad son KiB (3.072.000 / 1024 = 3000).
# 3. No: la dimensión (1024) es un dato del modelo, fijado al construirlo y entrenarlo. Como mucho
#    puedes recortar el vector a menos números (`dimensions`), nunca alargarlo.
#
# </details>
