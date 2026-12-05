# %% [markdown]
# # Lección 3 · ¿Cuánto cuesta buscar? Fuerza bruta vs. búsqueda aproximada
#
# **Objetivo:** medir con un cronómetro cuánto tarda la búsqueda exacta (fuerza bruta) según el
# número de vectores **N** y sus dimensiones **d**, calcular la memoria que ocupan en cada tipo de
# número (float32, float16, int8, binario) y ver con un experimento de juguete la idea de la
# **búsqueda aproximada (ANN)**: revisar solo una parte de los vectores, ganando velocidad a cambio
# de un poco de **recall**.
#
# **Tiempo estimado:** 45 minutos el camino principal (secciones 1 a 8). Las celdas marcadas
# **🔎 Profundizar** son opcionales: puedes saltarlas la primera vez.
#
# **Necesitas encendido:** nada. Usamos vectores aleatorios (no hace falta Ollama). Dos celdas
# 🔎 usan Ollama **si está encendido** (si no, se saltan con un aviso).
# La parte más grande usa unos 410 MB de RAM durante unos segundos.

# %%
import os
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np

from comun.config import DIR_DOCUMENTOS, DIR_SALIDAS, OLLAMA_URL

DIR_SALIDAS.mkdir(exist_ok=True)
rng = np.random.default_rng(42)  # semilla fija: mismos "datos" cada vez

D = 1024  # dimensiones de bge-m3


def ollama_disponible() -> bool:
    """True si Ollama responde (solo lo usan las celdas opcionales 🔎)."""
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=3)
        return True
    except Exception:
        return False


# %% [markdown]
# ## 1. ¿Por qué vectores aleatorios?
#
# Para medir **velocidad** y **memoria** no importa lo que significan los vectores: comparar un
# vector con otro cuesta lo mismo si representa "¿Hay wifi?" o si son números al azar. Así podemos
# probar con 100.000 vectores sin esperar a calcular 100.000 embeddings.
#
# ⚠️ Lo que **no** sirve medir con vectores al azar es la **calidad** de una búsqueda aproximada
# (su recall). Lo comprobarás con números en la sección 7.

# %%
def crear_base(n: int, d: int = D) -> np.ndarray:
    """n vectores aleatorios de d dimensiones, normalizados (largo 1), en float32."""
    base = rng.standard_normal((n, d), dtype=np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    return base


def buscar_fuerza_bruta(base: np.ndarray, consulta: np.ndarray, k: int = 5) -> np.ndarray:
    """Índices de los k vectores más parecidos (búsqueda exacta)."""
    sims = base @ consulta                       # N × d multiplicaciones
    candidatos = np.argpartition(-sims, k)[:k]   # los k mejores, sin ordenar todo
    return candidatos[np.argsort(-sims[candidatos])]


def miles(x: int) -> str:
    """Escribe un número con punto de miles, como en español: 1024000 -> '1.024.000'."""
    return f"{x:,}".replace(",", ".")


def dec(x: float, decimales: int = 1) -> str:
    """Escribe un decimal con coma, como en español: 4.1 -> '4,1'."""
    return f"{x:.{decimales}f}".replace(".", ",")


def memoria_mb(n: int, d: int = D, bytes_por_numero: float = 4) -> float:
    """N × d × bytes por número, en megabytes (1 MB = 1.000.000 bytes)."""
    return n * d * bytes_por_numero / 1_000_000


def medir_ms(base: np.ndarray, consultas: np.ndarray) -> float:
    """Mediana del tiempo (ms) de buscar cada consulta en la base."""
    buscar_fuerza_bruta(base, consultas[0])  # "calentamiento"
    mediciones = []
    for q in consultas:
        inicio = time.perf_counter()
        buscar_fuerza_bruta(base, q)
        mediciones.append((time.perf_counter() - inicio) * 1000)
    return float(np.median(mediciones))


# %% [markdown]
# ## 2. El cronómetro: 1k, 10k y 100k vectores
#
# Para cada tamaño medimos varias búsquedas y nos quedamos con la **mediana** (así un pico
# casual del sistema operativo no arruina la medición).

# %%
tamanos = [1_000, 10_000, 100_000]
tiempos_ms = []
for n in tamanos:
    base = crear_base(n)
    tiempos_ms.append(medir_ms(base, crear_base(15)))
    print(f"N = {miles(n):>7}  |  multiplicaciones por búsqueda = {miles(n * D):>13}  |  "
          f"memoria = {dec(memoria_mb(n)):>7} MB  |  tiempo = {dec(tiempos_ms[-1], 2):>7} ms")
    del base  # liberamos la RAM antes del siguiente tamaño

# %% [markdown]
# **Qué observar:** al multiplicar N por 10, el trabajo (multiplicaciones) y la memoria crecen
# **exactamente** por 10: N × d y N × d × 4 bytes. El tiempo crece **más o menos** en esa
# proporción, pero las mediciones son "ruidosas": con N pequeño pesan los costos fijos (preparar
# la operación cuesta casi lo mismo con 1.000 que con 10.000 vectores), así que puede crecer
# menos de ×10; y con N grande los datos ya no caben en la memoria rápida (caché) del procesador,
# así que puede crecer más de ×10. La idea clave: **el trabajo de la fuerza bruta sube en línea
# recta con N**, y para N grandes el tiempo lo sigue.

# %% [markdown]
# ## 3. La notación O(·) y la otra palanca: las dimensiones d
#
# Los informáticos resumen "cómo crece el costo" con la notación **O(·)** (se lee "orden de").
# No da segundos exactos: dice **qué pasa con el trabajo si los datos crecen**.
#
# | Notación | Se lee | Si los datos se duplican, el trabajo... | Ejemplo |
# |---|---|---|---|
# | O(1) | constante | no cambia | leer un punto por su id |
# | O(log N) | logarítmico | sube un poquito (un paso más) | buscar en un índice ordenado |
# | O(N) | lineal | se duplica | revisar una lista entera |
# | **O(N·d)** | lineal en N **y** en d | se duplica si duplicas N **o** si duplicas d | **la fuerza bruta** |
#
# La fuerza bruta es **O(N·d)**: cada una de las N comparaciones hace d multiplicaciones. Así que
# hay **dos** palancas: cuántos vectores tienes y cuántas dimensiones tiene cada uno. Medimos
# ahora una curva por cada d (64, 256, 768 y 1024).

# %%
dims = [64, 256, 768, 1024]
ns = [10_000, 50_000, 100_000]
tiempos_por_d = {}
for d_ in dims:
    tiempos_por_d[d_] = []
    for n in ns:
        base = crear_base(n, d_)
        tiempos_por_d[d_].append(medir_ms(base, crear_base(25, d_)))
        del base
    print(f"d = {d_:>4}: " + "  ".join(f"N={miles(n):>7} -> {dec(t, 2):>6} ms" for n, t in zip(ns, tiempos_por_d[d_])))

razon_medida = tiempos_por_d[1024][-1] / tiempos_por_d[768][-1]
print(f"\nCon N = 100.000: tiempo(1024) / tiempo(768) = {dec(razon_medida, 2)}  "
      f"(la teoría dice 1024 / 768 = {dec(1024 / 768, 2)})")
print(f"Pasar de 1024 a 768 dimensiones ahorra 1 - 768/1024 = {dec((1 - 768 / 1024) * 100, 0)} % "
      "de las multiplicaciones de cada búsqueda.")

fig, ax = plt.subplots(figsize=(7, 4))
for d_ in dims:
    ax.plot(ns, tiempos_por_d[d_], "o-", label=f"d = {d_}")
ax.set_xlabel("Número de vectores N")
ax.set_ylabel("Tiempo por búsqueda (ms)")
ax.set_title("Fuerza bruta: O(N·d) → una recta por cada d")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
ruta = DIR_SALIDAS / "n3_03_tiempo_por_dimension.png"
fig.savefig(ruta, dpi=110)
print("Gráfico guardado en", ruta)
plt.show()

# %% [markdown]
# **Qué observar:** cada curva sube en línea recta con N, y las de más dimensiones van más
# arriba. La razón medida 1024/768 suele quedar cerca de 1,33 (con N grande); el ruido del
# computador la mueve un poco.
#
# ⚠️ **Buscar ≠ embeber.** Este tiempo es solo el de **comparar** vectores ya calculados. Generar
# el embedding de la consulta con Ollama es otra cuenta, que depende del tamaño del **modelo**, de
# los tokens del texto, de si mandas los textos en lote y de si corre en GPU o CPU. En la
# lección 2 mediste ambos: con pocos vectores, embeber la consulta tarda **mucho más** que buscarla.

# %% [markdown]
# ## 4. Extrapolar: ¿y con millones?
#
# Si el coste es lineal, podemos estimar qué pasaría con 1 y 10 millones de vectores usando el
# tiempo medido con 100.000.

# %%
ms_por_vector = tiempos_ms[-1] / tamanos[-1]
for n in [1_000_000, 10_000_000]:
    ms = ms_por_vector * n
    print(f"N = {miles(n):>10}: ~{ms:8.0f} ms por búsqueda  ->  ~{dec(1000 / ms):>6} búsquedas por segundo"
          f"  |  memoria ~{dec(memoria_mb(n) / 1000):>5} GB")

# %% [markdown]
# Con 10 millones de vectores necesitarías unos 41 GB de RAM solo para los vectores y cada
# búsqueda revisaría 10.240 millones de multiplicaciones. Si 50 personas preguntan a la vez,
# la cola se hace eterna. Aquí es donde entra la **búsqueda aproximada**.

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(tamanos, tiempos_ms, "o-", color="#4b6cb7")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Número de vectores N (escala logarítmica)")
ax.set_ylabel("Tiempo por búsqueda (ms, log)")
ax.set_title(f"Fuerza bruta con d = {D}: el tiempo crece con N")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
ruta = DIR_SALIDAS / "n3_03_fuerza_bruta.png"
fig.savefig(ruta, dpi=110)
print("Gráfico guardado en", ruta)
plt.show()

# %% [markdown]
# ## 5. Memoria: N × d × bytes por número
#
# Hasta ahora dijimos "4 bytes por número" porque los embeddings salen en **float32**. Pero un
# número se puede guardar con menos precisión:
#
# | Tipo | Bytes por número | Un vector de bge-m3 (1024) | Un vector de nomic (768) |
# |---|---|---|---|
# | float32 | 4 | 4.096 B (4 KiB) | 3.072 B (3 KiB) |
# | float16 | 2 | 2.048 B | 1.536 B |
# | int8 | 1 | 1.024 B | 768 B |
# | binario (1 bit) | 1/8 | 128 B | 96 B |
#
# **Dimensión y precisión son palancas independientes**: 1024 dimensiones en float16 (2.048 B)
# ocupan **menos** que 768 en float32 (3.072 B).
#
# No nos creemos la tabla: guardamos de verdad 10.000 vectores de 1024 dimensiones con
# `np.save` en cada tipo y comparamos el tamaño del archivo con la cuenta teórica.

# %%
n_mem = 10_000
vecs = crear_base(n_mem, D)
lo, hi = np.quantile(vecs, [0.005, 0.995])  # rango para pasar a int8 (ver 🔎 comprimir vectores)
versiones = {
    "float32": (vecs, 4),
    "float16": (vecs.astype(np.float16), 2),
    "int8": (np.clip(np.round((vecs - lo) / (hi - lo) * 255 - 128), -128, 127).astype(np.int8), 1),
    "binario": (np.packbits(vecs > 0, axis=1), 1 / 8),  # 8 signos (+/-) por byte
}
print(f"{n_mem:,} vectores de {D} dimensiones guardados con np.save:".replace(",", "."))
for nombre, (arr, bpn) in versiones.items():
    ruta_tmp = DIR_SALIDAS / f"n3_03_vectores_{nombre}.npy"
    np.save(ruta_tmp, arr)
    real = os.path.getsize(ruta_tmp)
    teorico = int(n_mem * D * bpn)
    print(f"  {nombre:8s} teórico N×d×{dec(bpn, 3).rstrip('0').rstrip(',')} = {miles(teorico):>11} B"
          f"   archivo real = {miles(real):>11} B   (diferencia {real - teorico} B: la cabecera del .npy)")
    ruta_tmp.unlink()  # borramos el archivo de prueba
del vecs, versiones

# %% [markdown]
# La diferencia es siempre de unos 128 bytes: la **cabecera** del archivo `.npy` (dice la forma y
# el tipo). El resto coincide al byte con N × d × bytes por número.
#
# Ahora una calculadora: memoria solo de los vectores para tres tamaños de proyecto.

# %%
tipos = [("float32", 4), ("float16", 2), ("int8", 1), ("binario", 1 / 8)]
print(f"{'N':>12} {'d':>5} | " + " | ".join(f"{t:>9}" for t, _ in tipos))
for n in [10_000, 1_000_000, 100_000_000]:
    for d_ in [1024, 768]:
        celdas = []
        for _, bpn in tipos:
            mb = memoria_mb(n, d_, bpn)
            celdas.append(f"{dec(mb / 1000, 1):>6} GB" if mb >= 1000 else f"{dec(mb, 1):>6} MB")
        print(f"{miles(n):>12} {d_:>5} | " + " | ".join(f"{c:>9}" for c in celdas))

# %% [markdown]
# **Qué observar:** con 1 millón de vectores, 1024 dims en float32 ocupan ~4,1 GB y 768 dims
# ~3,1 GB. Pero 1024 en float16 (~2 GB) ya ocupan menos que 768 en float32. Y esto es **solo**
# la parte de los vectores: una base vectorial suma el grafo del índice, el payload y algo de
# margen (la regla práctica de Qdrant es multiplicar por ~1,5; el desglose está en el README §4).

# %% [markdown]
# ## 6. Búsqueda aproximada de juguete: el índice IVF
#
# Imagina una biblioteca enorme. En vez de revisar **todos** los libros, primero eliges las
# secciones que más se parecen a lo que buscas y revisas solo esas. Puede que el mejor libro
# esté en otra sección (lo pierdes), pero buscas muchísimo más rápido.
#
# Eso es un **IVF** (*Inverted File index*, índice de archivo invertido). Se usan dos nombres
# estándar que verás en FAISS, Milvus y pgvector:
#
# - **`nlist`**: en cuántos grupos (celdas) se reparten los vectores. Cada celda tiene un
#   **centroide** (su "centro").
# - **`nprobe`**: cuántas celdas abres al buscar (las de centroide más parecido a la consulta).
#
# ```
#   construir:  1) elegir nlist centroides   2) cada vector va a la celda de su centroide más cercano
#   buscar:     comparar la consulta con los nlist centroides -> abrir las nprobe mejores celdas
#               -> fuerza bruta SOLO dentro de ellas
# ```
#
# ¿Cómo se eligen los centroides? Lo ingenuo es tomar `nlist` vectores **al azar**. Lo que hacen
# las herramientas reales es **entrenar** con **k-means** (Lloyd, 1957): repetir "asigna cada
# vector a su centroide más cercano → mueve cada centroide al promedio de sus vectores" hasta que
# casi no cambie. Por eso se dice que IVF **se entrena**, y conviene entrenarlo con datos
# representativos (si después llegan temas nuevos, las celdas quedan mal repartidas).
# En FAISS es `IndexIVFFlat`, en Milvus `IVF_FLAT` y en pgvector `ivfflat` (allí `nlist` se llama
# `lists` y `nprobe`, `probes`).
#
# Los datos reales (embeddings de textos) no están repartidos al azar: tienen **estructura**. Para
# imitarla, fabricamos cada vector mezclando 8 "ingredientes" ocultos (como temas: café, precios,
# mascotas...) en distintas cantidades, más un poco de ruido. Así los vectores viven en una zona
# pequeña del espacio de 128 dimensiones, como pasa con los embeddings de verdad.

# %%
N, d = 200_000, 128
NLIST = 200  # cuántas celdas (grupos) usamos


def datos_con_estructura(n: int, d: int, ingredientes: int = 8, ruido: float = 0.2) -> np.ndarray:
    """n vectores fabricados mezclando unos pocos 'ingredientes' ocultos + ruido (como embeddings reales)."""
    receta = rng.standard_normal((ingredientes, d), dtype=np.float32)    # cada ingrediente es una dirección
    cantidades = rng.standard_normal((n, ingredientes), dtype=np.float32)  # cuánto de cada uno lleva cada vector
    x = cantidades @ receta + ruido * float(np.sqrt(ingredientes)) * rng.standard_normal((n, d), dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def asignar(datos: np.ndarray, centroides: np.ndarray) -> np.ndarray:
    """Índice del centroide más parecido para cada vector (por bloques, para no gastar mucha RAM)."""
    celda = np.empty(len(datos), dtype=np.int64)
    for i in range(0, len(datos), 50_000):
        celda[i : i + 50_000] = np.argmax(datos[i : i + 50_000] @ centroides.T, axis=1)
    return celda


def kmeans(datos: np.ndarray, k: int, iteraciones: int = 10, muestra: int = 20_000) -> np.ndarray:
    """k-means (algoritmo de Lloyd) sobre una muestra. Devuelve k centroides normalizados."""
    x = datos[rng.choice(len(datos), min(muestra, len(datos)), replace=False)]
    centroides = x[rng.choice(len(x), k, replace=False)].copy()  # arranque: k puntos al azar
    for _ in range(iteraciones):
        celda = np.argmax(x @ centroides.T, axis=1)              # 1) asignar
        for c in range(k):                                       # 2) mover al promedio
            miembros = x[celda == c]
            # si una celda quedó vacía, la volvemos a sembrar con un punto cualquiera
            centroides[c] = miembros.mean(axis=0) if len(miembros) else x[rng.integers(len(x))]
        centroides /= np.linalg.norm(centroides, axis=1, keepdims=True)
    return centroides


class IVF:
    """Índice IVF de juguete: celdas con centroide + fuerza bruta dentro de las celdas abiertas."""

    def __init__(self, datos: np.ndarray, nlist: int, entrenar: str = "kmeans"):
        if entrenar == "kmeans":
            self.centroides = kmeans(datos, nlist)
        else:  # "azar": nlist vectores cualquiera como representantes
            self.centroides = datos[rng.choice(len(datos), nlist, replace=False)]
        celda = asignar(datos, self.centroides)
        orden = np.argsort(celda, kind="stable")  # cada celda queda como un bloque contiguo
        self.datos, self.ids = datos[orden], orden
        self.limites = np.searchsorted(celda[orden], np.arange(nlist + 1))
        self.tamanos = np.diff(self.limites)

    def buscar(self, consulta: np.ndarray, k: int = 10, nprobe: int = 5) -> tuple[np.ndarray, int]:
        """Busca solo en las nprobe celdas más cercanas. Devuelve (ids, cuántos vectores comparó)."""
        mejores = np.argsort(-(self.centroides @ consulta))[:nprobe]
        ids, sims = [], []
        for c in mejores:
            bloque = slice(self.limites[c], self.limites[c + 1])
            sims.append(self.datos[bloque] @ consulta)
            ids.append(self.ids[bloque])
        sims, ids = np.concatenate(sims), np.concatenate(ids)
        k_real = min(k, len(sims))
        top = np.argpartition(-sims, k_real - 1)[:k_real]
        return ids[top[np.argsort(-sims[top])]], len(sims) + len(self.centroides)


def consultas_cerca_de(datos: np.ndarray, n: int = 50, ruido: float = 0.05) -> np.ndarray:
    """Consultas parecidas a vectores de la base (como preguntas sobre temas que sí existen)."""
    q = datos[rng.choice(len(datos), n, replace=False)] + ruido * rng.standard_normal((n, datos.shape[1]), dtype=np.float32)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def verdaderos_vecinos(datos: np.ndarray, consultas: np.ndarray, k: int = 10) -> list[set]:
    return [set(buscar_fuerza_bruta(datos, q, k).tolist()) for q in consultas]


def medir_recall(indice: IVF, consultas, verdaderos, nprobes, n_total, k: int = 10, mostrar=True):
    """recall@k, ms y % de vectores comparados para cada nprobe."""
    filas = []
    for nprobe in nprobes:
        aciertos, comparados, inicio = 0, 0, time.perf_counter()
        for q, verdad in zip(consultas, verdaderos):
            ids, n_comp = indice.buscar(q, k=k, nprobe=nprobe)
            aciertos += len(verdad & set(ids.tolist()))
            comparados += n_comp
        ms = (time.perf_counter() - inicio) * 1000 / len(consultas)
        recall = aciertos / (k * len(consultas))
        pct = comparados / len(consultas) / n_total * 100
        filas.append((nprobe, recall, ms, pct))
        if mostrar:
            print(f"   nprobe = {nprobe:2d}: compara ~{dec(pct):>5} % de los vectores, "
                  f"{dec(ms, 2):>6} ms por búsqueda, recall@{k} = {dec(recall, 2)}")
    return filas


datos = datos_con_estructura(N, d)
print(f"Datos: {miles(N)} vectores de {d} dimensiones ({memoria_mb(N, d):.0f} MB)")

inicio = time.perf_counter()
ivf_azar = IVF(datos, NLIST, entrenar="azar")
t_azar = time.perf_counter() - inicio
inicio = time.perf_counter()
ivf = IVF(datos, NLIST, entrenar="kmeans")
t_kmeans = time.perf_counter() - inicio
print(f"IVF con centroides AL AZAR: construido en {dec(t_azar, 1)} s; celda más chica "
      f"{miles(int(ivf_azar.tamanos.min()))} vectores, más grande {miles(int(ivf_azar.tamanos.max()))}")
print(f"IVF entrenado con K-MEANS:  construido en {dec(t_kmeans, 1)} s; celda más chica "
      f"{miles(int(ivf.tamanos.min()))} vectores, más grande {miles(int(ivf.tamanos.max()))}")

# %% [markdown]
# ## 7. Medir el trato: recall@10 vs. velocidad
#
# **recall@10** = de los 10 vecinos verdaderos (los que da la fuerza bruta), ¿cuántos encontró
# la búsqueda aproximada? Lo promediamos sobre 50 consultas. Comparamos **antes** (centroides al
# azar) y **después** (centroides entrenados con k-means), con el mismo `nprobe`.
#
# ⚠️ **Este recall no es el recall del RAG.** Aquí "recall del índice" compara la búsqueda
# aproximada con la **exacta**: mide cuánto pierde el atajo, no si el resultado responde bien la
# pregunta. En el nivel 5 verás otro "recall" (¿el trozo **correcto** para la pregunta salió entre
# los k primeros?), que depende sobre todo del modelo de embeddings y del troceado. Se llaman
# igual, pero miden cosas distintas: puedes tener recall del índice = 1,00 (búsqueda exacta) y un
# RAG que igual no encuentra la respuesta.

# %%
consultas = consultas_cerca_de(datos)
inicio = time.perf_counter()
verdaderos = verdaderos_vecinos(datos, consultas)
ms_exacta = (time.perf_counter() - inicio) * 1000 / len(consultas)
print(f"Fuerza bruta: compara {miles(N)} vectores, {dec(ms_exacta, 2)} ms por búsqueda, recall@10 = 1,00 (por definición)\n")

NPROBES = [1, 2, 5, 10, 20, 50]
print("ANTES · IVF con centroides al azar:")
res_azar = medir_recall(ivf_azar, consultas, verdaderos, NPROBES, N)
print("\nDESPUÉS · IVF entrenado con k-means:")
resultados = medir_recall(ivf, consultas, verdaderos, NPROBES, N)

# %% [markdown]
# **Qué observar:**
#
# - Con **pocas celdas** (`nprobe` bajo) comparas una pequeña parte de los vectores y vas mucho
#   más rápido, pero el recall baja: algunos vecinos verdaderos estaban en celdas que no abriste.
# - Con **más celdas** el recall se acerca a 1, pero la velocidad se acerca a la de fuerza bruta.
# - Con k-means las celdas quedan **más parejas** (mira la celda más chica y la más grande) y siguen
#   la forma real de los datos: con el mismo `nprobe` revisas una fracción parecida y pierdes menos
#   vecinos que con centroides al azar.
# - Los tiempos dependen de tu computador; el **porcentaje de vectores comparados** no, y es la
#   mejor medida del ahorro.
#
# Las bases vectoriales te dejan elegir este punto. En Qdrant, el parámetro `hnsw_ef` de la
# búsqueda dice cuántos candidatos explorar (más = más recall, más lento): lo usarás en la lección 4.

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for filas, color, nombre in [(res_azar, "#999999", "centroides al azar"), (resultados, "#c08552", "k-means")]:
    ax.plot([r[3] for r in filas], [r[1] for r in filas], "o-", color=color, label=nombre)
for n_p, rec, _, pct in resultados:
    ax.annotate(f"nprobe={n_p}", (pct, rec), textcoords="offset points", xytext=(5, -12), fontsize=8)
ax.axhline(1.0, color="gray", ls="--", lw=1)
ax.set_xlabel("% de vectores comparados (menos = más rápido)")
ax.set_ylabel("recall@10")
ax.set_title("El trato de la búsqueda aproximada: recall vs. trabajo")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
ruta = DIR_SALIDAS / "n3_03_recall_vs_velocidad.png"
fig.savefig(ruta, dpi=110)
print("Gráfico guardado en", ruta)
plt.show()

# %% [markdown]
# ## 8. ¿Vectores al azar para medir recall? No.
#
# En la sección 1 dijimos que los vectores aleatorios sirven para tiempo y memoria. Veamos qué
# pasa si medimos el **recall** del mismo IVF (entrenado igual, con k-means) sobre vectores
# **uniformes al azar**, que no tienen ninguna estructura, frente a vectores **con estructura**.

# %%
N_PRUEBA = 50_000
for nombre, base_prueba in [
    ("con estructura (como los reales)", datos_con_estructura(N_PRUEBA, d)),
    ("uniformes al azar", crear_base(N_PRUEBA, d)),
]:
    indice = IVF(base_prueba, 50)
    q_prueba = consultas_cerca_de(base_prueba)
    print(f"Vectores {nombre}:")
    medir_recall(indice, q_prueba, verdaderos_vecinos(base_prueba, q_prueba), [1, 5], N_PRUEBA)
    del base_prueba, indice

# %% [markdown]
# **Conclusión en voz alta:** con vectores uniformes al azar el **mismo** índice parece mucho peor,
# porque no hay estructura: los vecinos de una consulta están repartidos por todas las celdas. Los
# embeddings reales sí tienen estructura (temas, idiomas, estilos), así que el índice funciona
# mejor con ellos. Moraleja: **los vectores aleatorios sirven para medir tiempo y memoria, no para
# medir recall**. Para medir recall usa tus embeddings reales (o, al menos, datos con grupos).
#
# (Con embeddings reales de bge-m3 harían falta miles de textos distintos; la FAQ de Nébula tiene 8.)

# %% [markdown]
# ## 9. ¿Plano, HNSW o IVF? Y ¿cuánto aporta un ANN a Nébula Café?
#
# | | Plano (fuerza bruta) | HNSW (grafo) | IVF (celdas) |
# |---|---|---|---|
# | Exacto | Sí (recall = 1) | No (recall < 1, ajustable con `ef`) | No (ajustable con `nprobe`) |
# | Ideal para | Hasta decenas de miles de vectores; filtros muy restrictivos | Millones, buena latencia y recall | Muchos vectores con poca RAM |
# | RAM extra | Ninguna | El grafo (enlaces por vector) | Poca (los centroides) |
# | Inserciones | Inmediatas | Sí, se van agregando al grafo | Sí, pero si cambian los temas hay que reentrenar |
# | Entrenamiento | No | No | Sí (k-means) |
#
# Un filtro muy restrictivo (por ejemplo, "solo 50 de 1 millón de puntos cumplen") es un caso
# donde la fuerza bruta sobre esos pocos candidatos gana: Qdrant lo decide solo (lo verás en la
# lección 5 con los índices de payload).
#
# ¿Y la FAQ de Nébula Café?

# %%
n_nebula = 8
vec_nebula = crear_base(n_nebula, D)
q = crear_base(1, D)[0]
inicio = time.perf_counter()
for _ in range(1000):
    buscar_fuerza_bruta(vec_nebula, q, k=3)
us = (time.perf_counter() - inicio) * 1_000_000 / 1000
print(f"Nébula: {n_nebula} vectores × {D} = {miles(n_nebula * D)} multiplicaciones -> ~{dec(us, 0)} microsegundos por búsqueda.")
print("Un índice aproximado no puede ahorrar nada que se note aquí: con el corpus de Nébula, un ANN no aporta nada.")

# %% [markdown]
# ---
# ## 🔎 Profundizar (opcional): la maldición de la dimensionalidad
#
# Richard **Bellman** acuñó la expresión en **1957**: en muchas dimensiones, el espacio es tan
# enorme que la intuición de 2D falla. Dos efectos que puedes medir:
#
# 1. Dos vectores **al azar** quedan casi perpendiculares: su coseno se concentra cerca de 0, con
#    una desviación de aproximadamente **1/√d**.
# 2. Desde una consulta al azar, la distancia al **más cercano** se parece a la distancia al **más
#    lejano**: el cociente (máx − mín) / mín tiende a 0. "Más cercano" pierde sentido.
#
# ¿Por qué entonces funciona buscar con embeddings? Porque **no son azar**: viven agrupados en
# una parte pequeña del espacio (tienen "menos dimensiones efectivas", como nuestros vectores
# hechos con 8 ingredientes). Y por eso los índices
# aproximados son difíciles: cuanto más se parecen a datos al azar, peor les va (lo viste en la
# sección 8).

# %%
fig, ejes = plt.subplots(1, 5, figsize=(15, 3), sharey=True)
for ax, d_ in zip(ejes, [2, 10, 100, 768, 1024]):
    x = crear_base(1000, d_)
    cosenos = (x @ x.T)[np.triu_indices(1000, k=1)]
    dist = np.linalg.norm(x[1:] - x[0], axis=1)  # distancias desde el vector 0 a los otros 999
    print(f"d = {d_:>4}: desviación de los cosenos = {dec(cosenos.std(), 3)} (1/√d = {dec(1 / np.sqrt(d_), 3)})"
          f"  |  (máx − mín) / mín de las distancias = {dec((dist.max() - dist.min()) / dist.min(), 2)}")
    ax.hist(cosenos, bins=60, range=(-1, 1), color="#4b6cb7")
    ax.set_title(f"d = {d_}")
    ax.set_xlabel("coseno entre pares al azar")
fig.suptitle("Vectores al azar: el coseno se concentra en 0 al subir d")
fig.tight_layout()
ruta = DIR_SALIDAS / "n3_03_maldicion_dimensionalidad.png"
fig.savefig(ruta, dpi=110)
print("Gráfico guardado en", ruta)
plt.show()


def frases_nebula() -> tuple[list[str], list[str]]:
    """Frases (líneas con contenido) de cada documento de Nébula y su archivo de origen."""
    import re

    frases, fuentes = [], []
    for ruta_doc in sorted(DIR_DOCUMENTOS.glob("*.md")):
        for linea in ruta_doc.read_text(encoding="utf-8").splitlines():
            linea = re.sub(r"^[-*]\s+|\*\*", "", linea.strip())
            if len(linea) >= 25 and not linea.startswith(("#", "|")):
                frases.append(linea)
                fuentes.append(ruta_doc.name)
    return frases, fuentes


HAY_OLLAMA = ollama_disponible()
if HAY_OLLAMA:
    from comun import embed

    frases, fuentes = frases_nebula()
    V_frases = embed(frases)
    V_frases /= np.linalg.norm(V_frases, axis=1, keepdims=True)
    cos_reales = (V_frases @ V_frases.T)[np.triu_indices(len(frases), k=1)]
    print(f"\nFrases REALES de Nébula con bge-m3 (d = {V_frases.shape[1]}): coseno medio = {dec(cos_reales.mean(), 2)}, "
          f"desviación = {dec(cos_reales.std(), 2)}. Al azar con d = 1024 sería media ≈ 0 y desviación ≈ 0,03.")
    print("Los embeddings reales no son azar: están agrupados, y por eso 'el más cercano' sí significa algo.")
else:
    print("\n(Ollama no responde: me salto la comparación con frases reales.)")

# %% [markdown]
# ## 🔎 Profundizar (opcional): centroides y k-means con frases de Nébula
#
# Un **centroide** es el promedio de varios vectores: el "centro" de un grupo. Sirve para resumir
# un documento o para clasificar por cercanía al centroide. k-means (**Lloyd, 1957**; publicado en
# 1982) es justamente "repetir: asignar al centroide más cercano y recalcular promedios".
#
# Tres pruebas con las frases de los documentos de Nébula (necesita Ollama):
#
# 1. Calculamos el centroide de cada documento.
# 2. Clasificamos las preguntas de `datos/evaluacion.json` por el centroide más cercano y vemos
#    cuántas caen en su documento correcto.
# 3. Promediamos dos frases muy distintas (mascotas + un precio de la carta): ese centroide no
#    representa bien a ninguna de las dos.

# %%
if HAY_OLLAMA:
    import json

    from comun import embed
    from comun.config import ARCHIVO_EVALUACION

    docs = sorted(set(fuentes))
    centroides_doc = np.array([V_frases[[i for i, f in enumerate(fuentes) if f == doc]].mean(axis=0) for doc in docs])
    print("Largo de cada centroide (los promedios 'se encogen', < 1):",
          ", ".join(f"{doc.split('.')[0]}={dec(n, 2)}" for doc, n in zip(docs, np.linalg.norm(centroides_doc, axis=1))))
    centroides_doc /= np.linalg.norm(centroides_doc, axis=1, keepdims=True)

    evaluacion = [e for e in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"] if e.get("fuente")]
    Q = embed([e["pregunta"] for e in evaluacion])
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    por_centroide = np.argmax(Q @ centroides_doc.T, axis=1)
    aciertos = sum(docs[p] == e["fuente"] for p, e in zip(por_centroide, evaluacion))
    print(f"\nClasificar por el centroide más cercano: {aciertos} de {len(evaluacion)} preguntas en su documento correcto.")
    for p, e in zip(por_centroide, evaluacion):
        if docs[p] != e["fuente"]:
            print(f"   falla: {e['pregunta'][:60]!r} -> {docs[p]} (era {e['fuente']})")

    a = embed("Se admiten perros y gatos con correa o transportín en la terraza y en el salón principal.")[0]
    b = embed("Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $3.900.")[0]
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    centro = (a + b) / 2
    print(f"\nCentroide de [mascotas] + [precio del Café Aurora]: largo {dec(np.linalg.norm(centro), 2)} (antes de normalizar)")
    centro /= np.linalg.norm(centro)
    for pregunta in ["¿Puedo llevar a mi perro?", "¿Cuánto cuesta el Café Aurora?"]:
        v = embed(pregunta)[0]
        v /= np.linalg.norm(v)
        print(f"   {pregunta:32s} coseno con mascotas = {dec(v @ a, 3)} | con precio = {dec(v @ b, 3)} | con el centroide = {dec(v @ centro, 3)}")
    print("Para cada pregunta concreta, la frase original gana al centroide: el promedio de cosas distintas")
    print("queda 'entre medio' y no representa bien a ninguna.")
else:
    print("(Ollama no responde: me salto esta celda opcional.)")

# %% [markdown]
# ## 🔎 Profundizar (opcional): LSH, un "hash" que junta lo parecido
#
# **LSH** (*Locality-Sensitive Hashing*, Indyk y Motwani, **1998**) es otra forma de no revisar
# todo. La versión más simple: tomas `b` direcciones al azar (hiperplanos) y, para cada vector,
# anotas **de qué lado** de cada una queda (1 si el producto punto es positivo, 0 si no). Vectores
# parecidos caen casi siempre del mismo lado, así que tienen **códigos de bits parecidos**.
#
# Al buscar: calculas el código de la consulta, eliges los vectores con el código más parecido
# (menos bits distintos = **distancia de Hamming**) y solo a esos los comparas de verdad.
# ¡Es la misma idea que la **cuantización binaria** (guardar 1 bit por dimensión)!

# %%
N_LSH = 20_000
datos_lsh = datos[:N_LSH]
q_lsh = consultas_cerca_de(datos_lsh)
verdad_lsh = verdaderos_vecinos(datos_lsh, q_lsh)
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)  # bits en 1 de cada byte
CANDIDATOS = 400  # revisamos de verdad solo el 2 % de los vectores
for bits in [16, 64, 256]:
    planos = rng.standard_normal((d, bits), dtype=np.float32)
    codigos = np.packbits(datos_lsh @ planos > 0, axis=1)
    aciertos_solo_codigo = aciertos_reordenando = 0
    for q, verdad in zip(q_lsh, verdad_lsh):
        codigo_q = np.packbits(q @ planos > 0)
        hamming = POPCOUNT[np.bitwise_xor(codigos, codigo_q)].sum(axis=1)
        orden_h = np.argsort(hamming, kind="stable")
        aciertos_solo_codigo += len(verdad & set(orden_h[:10].tolist()))
        cand = orden_h[:CANDIDATOS]
        mejores = cand[np.argsort(-(datos_lsh[cand] @ q))[:10]]
        aciertos_reordenando += len(verdad & set(mejores.tolist()))
    total = 10 * len(q_lsh)
    print(f"{bits:3d} bits ({bits // 8:2d} bytes por vector): recall@10 solo con el código = {dec(aciertos_solo_codigo / total, 2)}"
          f" | revisando {CANDIDATOS} candidatos ({dec(CANDIDATOS / N_LSH * 100, 0)} %) y reordenando = {dec(aciertos_reordenando / total, 2)}")

# %% [markdown]
# **Qué observar:** con 16 bits el código es tan corto que muchos vectores comparten código y se
# pierden vecinos; con 256 bits el código ya separa bien y, revisando solo el 2 %, el recall sube
# mucho. Eso de "buscar con los códigos y luego **reordenar** con los vectores originales" es
# exactamente el *rescore* que usa Qdrant con la cuantización (siguiente celda y lección 4).

# %% [markdown]
# ## 🔎 Profundizar (opcional): comprimir vectores a int8 y a binario
#
# **Cuantización escalar (int8):** cada número float32 (4 bytes) se convierte en un entero de
# 8 bits (1 byte). Se elige un rango [mín, máx] y se reparte en 256 escalones. Para que unos pocos
# valores extremos no estiren el rango, se usa un **cuantil** (por ejemplo `quantile=0.99`: el rango
# cubre el 99 % central de los valores y los extremos se recortan).
#
# Se pierde algo de precisión, así que el truco es:
#
# 1. buscar con los vectores comprimidos **k × oversampling** candidatos (por ejemplo 2 × 10 = 20),
# 2. **reordenar** (*rescore*) esos candidatos con los vectores originales y quedarse con k.
#
# **Binaria:** 1 bit por número (su signo): 32 veces menos memoria, pero mucho más gruesa; casi
# siempre se usa con rescore y más oversampling.

# %%
N_Q = 50_000
x = datos[:N_Q]
q_c = consultas_cerca_de(x)
verdad_c = verdaderos_vecinos(x, q_c)
lo, hi = np.quantile(x, [0.005, 0.995])  # quantile = 0.99
x_int8 = np.clip(np.round((x - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
x_aprox = x_int8.astype(np.float32) / 255 * (hi - lo) + lo  # "descomprimir" para comparar
x_bin = np.packbits(x > 0, axis=1)


def recall_comprimido(sims_aprox_fn, oversampling: int) -> float:
    aciertos = 0
    for q, verdad in zip(q_c, verdad_c):
        cand = np.argpartition(-sims_aprox_fn(q), 10 * oversampling)[: 10 * oversampling]
        if oversampling > 1:  # rescore: reordenar los candidatos con los vectores originales
            cand = cand[np.argsort(-(x[cand] @ q))]
        aciertos += len(verdad & set(cand[:10].tolist()))
    return aciertos / (10 * len(q_c))


sims_int8 = lambda q: x_aprox @ q
sims_bin = lambda q: -POPCOUNT[np.bitwise_xor(x_bin, np.packbits(q > 0))].sum(axis=1).astype(np.float32)
print(f"Memoria de {miles(N_Q)} vectores de {d} dims: float32 = {dec(x.nbytes / 1e6, 1)} MB | "
      f"int8 = {dec(x_int8.nbytes / 1e6, 1)} MB | binario = {dec(x_bin.nbytes / 1e6, 2)} MB")
print(f"int8    sin rescore: recall@10 = {dec(recall_comprimido(sims_int8, 1), 2)} | "
      f"con rescore y oversampling 2: {dec(recall_comprimido(sims_int8, 2), 2)}")
print(f"binario sin rescore: recall@10 = {dec(recall_comprimido(sims_bin, 1), 2)} | "
      f"con rescore y oversampling 10: {dec(recall_comprimido(sims_bin, 10), 2)}")

fig, ax = plt.subplots(figsize=(5, 5))
muestra = rng.choice(N_Q, 3000, replace=False)
ax.scatter(x[muestra] @ q_c[0], x_aprox[muestra] @ q_c[0], s=4, alpha=0.5)
ax.plot([-1, 1], [-1, 1], color="gray", lw=1, ls="--")
ax.set_xlabel("coseno real (float32)")
ax.set_ylabel("coseno con int8")
ax.set_title("int8: casi sobre la diagonal")
fig.tight_layout()
ruta = DIR_SALIDAS / "n3_03_int8_vs_float32.png"
fig.savefig(ruta, dpi=110)
print("Gráfico guardado en", ruta)
plt.show()

# %% [markdown]
# **Qué observar:** int8 ocupa 4 veces menos y casi no pierde recall; con un poco de oversampling y
# rescore recupera prácticamente todo. El binario ocupa 32 veces menos, pierde bastante por sí solo,
# y necesita más candidatos para recuperarse.
#
# Ojo: Qdrant, al cuantizar, **conserva los vectores originales** (en disco) justamente para poder
# hacer el rescore. Es distinto de guardar directamente en float16/uint8 (`VectorParams(datatype=...)`),
# donde el original se pierde. Y es distinto también de la cuantización de los **pesos del modelo**
# (lo que dice `ollama show`): eso hace que el modelo ocupe menos VRAM, pero sus vectores siguen
# saliendo en float32. Lo verás en Qdrant en la lección 4.

# %% [markdown]
# ## 🔎 Profundizar (opcional): HNSW por dentro con un grafo en 2D
#
# HNSW se apoya en dos ideas:
#
# - **Mundo pequeño** (Milgram, 1967; Watts y Strogatz, 1998): en una red con algunos enlaces
#   largos, llegas a cualquier nodo en pocos saltos ("seis grados de separación").
# - **Skip lists** (Pugh, 1990): varias capas, de pocas paradas (saltos largos) a todas (pasos cortos).
#
# La búsqueda es **voraz**: estás en un nodo, miras a sus vecinos y saltas al que esté más cerca de
# la consulta; repites hasta que ningún vecino mejora. Construimos un grafo de 2.000 puntos en 2D
# donde cada punto se une a sus `M` vecinos más cercanos y medimos con 300 consultas cuántas veces
# llega al verdadero más cercano y cuántas distancias calcula. Luego agregamos una **capa de
# arriba** con solo el 5 % de los puntos (la "autopista").

# %%
pts = rng.random((2000, 2))
dist_todos = np.linalg.norm(pts[:, None] - pts[None], axis=2)  # 2000 × 2000 distancias


def grafo_knn(indices: np.ndarray, m: int) -> dict:
    """Une cada punto con sus m vecinos más cercanos (y al revés, para que sea navegable)."""
    sub = dist_todos[np.ix_(indices, indices)]
    vecinos = {int(i): set() for i in indices}
    for fila, i in enumerate(indices):
        for j in indices[np.argsort(sub[fila])[1 : m + 1]]:
            vecinos[int(i)].add(int(j))
            vecinos[int(j)].add(int(i))
    return vecinos


def voraz(grafo: dict, inicio: int, q: np.ndarray) -> tuple[int, list, int]:
    """Búsqueda voraz: salta al vecino más cercano a q hasta que ninguno mejore."""
    actual, camino, evaluadas = inicio, [inicio], 1
    d_actual = np.linalg.norm(pts[actual] - q)
    while True:
        vecinos = list(grafo[actual])
        dists = np.linalg.norm(pts[vecinos] - q, axis=1)
        evaluadas += len(vecinos)
        mejor = int(np.argmin(dists))
        if dists[mejor] >= d_actual:
            return actual, camino, evaluadas
        actual, d_actual = vecinos[mejor], dists[mejor]
        camino.append(actual)


todos = np.arange(len(pts))
arriba = rng.choice(len(pts), 100, replace=False)  # capa 1: el 5 % de los puntos
consultas_2d = rng.random((300, 2))
verdadero = np.argmin(np.linalg.norm(pts[None] - consultas_2d[:, None], axis=2), axis=1)
for m in [2, 4, 8, 16]:
    capa0 = grafo_knn(todos, m)
    capa1 = grafo_knn(arriba, m)
    for capas in [1, 2]:
        exitos = evaluadas_total = 0
        for q, v in zip(consultas_2d, verdadero):
            entrada = int(arriba[0])
            evaluadas_arriba = 0
            if capas == 2:  # primero la autopista, luego bajamos a la capa 0 desde donde quedamos
                entrada, _, evaluadas_arriba = voraz(capa1, entrada, q)
            final, _, ev = voraz(capa0, entrada, q)
            exitos += final == v
            evaluadas_total += ev + evaluadas_arriba
        print(f"M = {m:2d}, {capas} capa(s): encuentra el más cercano en {dec(exitos / len(consultas_2d) * 100, 0):>3} % "
              f"de las consultas, calculando ~{evaluadas_total // len(consultas_2d):>4} distancias (de {miles(len(pts))})")

# Dibujamos el grafo (M = 4) y el camino de una búsqueda
capa0, capa1 = grafo_knn(todos, 4), grafo_knn(arriba, 4)
q = np.array([0.82, 0.18])
entrada, camino_arriba, _ = voraz(capa1, int(arriba[0]), q)
final, camino_abajo, _ = voraz(capa0, entrada, q)
fig, ax = plt.subplots(figsize=(6, 6))
for i, vec in capa0.items():
    for j in vec:
        if i < j:
            ax.plot(*pts[[i, j]].T, color="#dddddd", lw=0.4, zorder=1)
ax.scatter(*pts.T, s=3, color="#999999", zorder=2)
ax.scatter(*pts[arriba].T, s=18, color="#4b6cb7", zorder=3, label="capa 1 (autopista)")
ax.plot(*pts[camino_arriba].T, "-o", color="#4b6cb7", lw=2, ms=4, zorder=4)
ax.plot(*pts[camino_abajo].T, "-o", color="#d62728", lw=2, ms=3, zorder=5, label="camino en la capa 0")
ax.scatter(*q, marker="*", s=250, color="#ffbf00", edgecolor="black", zorder=6, label="consulta")
ax.set_title("Búsqueda voraz en un grafo navegable (M = 4, 2 capas)")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
ruta = DIR_SALIDAS / "n3_03_grafo_navegable.png"
fig.savefig(ruta, dpi=110)
print("Gráfico guardado en", ruta)
plt.show()

# %% [markdown]
# **Qué observar:**
#
# - Con **M = 2** la búsqueda voraz se **atasca** a menudo en un "falso mínimo" (un nodo cuyos
#   vecinos están todos más lejos, aunque el verdadero más cercano esté en otra parte). Con más
#   vecinos por nodo casi siempre llega, pero calcula más distancias. Ese es el parámetro **m** de
#   HNSW (16 por defecto en Qdrant).
# - La **capa de arriba** acerca rápido a la zona correcta: con 2 capas se calculan menos
#   distancias que empezando lejos en la capa 0.
# - El HNSW de verdad no es puramente voraz en la capa 0: mantiene una **lista de candidatos** de
#   tamaño `ef` (los mejores encontrados hasta ahora) y sigue explorando desde ellos. Eso evita casi
#   todos los atascos. Más `ef` = más recall y más trabajo.

# %% [markdown]
# ## Resumen
#
# - **Fuerza bruta** = exacta, simple, coste **O(N·d)**. Perfecta hasta decenas de miles de vectores.
# - Bajar de 1024 a 768 dimensiones ahorra ~25 % del trabajo de buscar (no del de embeber).
# - **Memoria** ≈ N × d × bytes por número: 4 (float32), 2 (float16), 1 (int8), 1/8 (binario).
#   Dimensión y precisión son palancas independientes.
# - **Búsqueda aproximada (ANN)** = revisar solo una parte. IVF: `nlist` celdas entrenadas con
#   k-means y `nprobe` celdas abiertas. HNSW: grafo por capas con `m`, `ef_construct` y `ef`.
# - El **recall del índice** compara con la búsqueda exacta; no es el recall del RAG.
# - Mide el recall con datos que se parezcan a los reales, nunca con vectores al azar.
#
# En la próxima lección dejas de programar todo esto a mano y empiezas con **Qdrant**.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Cambia `D = 1024` por `D = 384` (la dimensión de modelos más pequeños como all-minilm). ¿Cuánto
#    bajan el tiempo y la memoria? ¿Coincide con lo que predice N × d?
# 2. En `datos_con_estructura`, cambia `ingredientes = 8` por `32` (datos más "desordenados", más
#    parecidos al azar). ¿Qué le pasa al recall con `nprobe = 5`? Moraleja: la búsqueda aproximada
#    funciona porque los datos tienen estructura.
# 3. Cambia `NLIST = 200` por `NLIST = 1000` (celdas más chicas). ¿Cómo cambian el % comparado y el
#    recall con `nprobe = 5`?
# 4. Calcula a mano la memoria de 2.000.000 de vectores de 768 dimensiones en float16 y compárala con
#    `memoria_mb(2_000_000, 768, 2)`.

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. Si con 100.000 vectores una búsqueda tarda 20 ms, ¿cuánto esperarías con 1.000.000?
# 2. ¿Cuánta memoria ocupan 1.000.000 de vectores de 1024 dimensiones en float32? ¿Y en float16?
# 3. ¿Qué significa un recall@10 de 0,9 en un índice aproximado? ¿Es lo mismo que el recall de un RAG?
#
# <details><summary>Ver respuestas</summary>
#
# 1. Unos 200 ms: el coste de la fuerza bruta es O(N·d), crece en línea recta con N.
# 2. 1.000.000 × 1024 × 4 = 4.096.000.000 bytes ≈ 4,1 GB; en float16, la mitad (≈ 2,05 GB).
# 3. Que, en promedio, la búsqueda aproximada encontró 9 de los 10 vecinos que da la búsqueda exacta.
#    No: el recall del RAG mide si el trozo correcto para la pregunta aparece entre los k primeros.
#
# </details>
