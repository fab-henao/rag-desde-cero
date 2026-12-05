# %% [markdown]
# # Lección 2 · Tu propia mini base vectorial con numpy
#
# **Objetivo:** construir, paso a paso, una pequeña "base de datos vectorial" en memoria:
# guardar textos con sus vectores, buscar los k más parecidos, añadir datos extra (metadatos)
# para filtrar y guardarla en disco. Al final verás sus límites, que son justo la razón por la
# que existen las bases vectoriales de verdad.
#
# **Tiempo estimado:** 45 minutos.
#
# **Necesitas encendido:** Ollama con `bge-m3`.

# %%
import json
import time
import urllib.request

import numpy as np

from comun import embed, modelos_instalados
from comun.config import DIR_DOCUMENTOS, DIR_SALIDAS, MODELO_EMBEDDINGS, OLLAMA_URL


def comprobar_ollama():
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=3)
    except Exception:
        raise SystemExit(f"No encuentro Ollama en {OLLAMA_URL}. Ábrelo (o ejecuta `ollama serve`) y reintenta.")
    if not any(m.startswith(MODELO_EMBEDDINGS) for m in modelos_instalados()):
        raise SystemExit(f"Falta el modelo {MODELO_EMBEDDINGS}. Descárgalo con: ollama pull {MODELO_EMBEDDINGS}")
    print(f"[OK] Ollama listo con {MODELO_EMBEDDINGS}.")


comprobar_ollama()
DIR_SALIDAS.mkdir(exist_ok=True)

# %% [markdown]
# ## 1. La idea en una imagen
#
# ```
#   textos (lista)                 vectores (matriz numpy, una fila por texto)
#   0 "¿Hay wifi?..."        --->  [ 0.01, -0.03, ...,  0.04]
#   1 "¿Aceptan reservas?.." --->  [-0.02,  0.05, ..., -0.01]
#   ...
#
#   buscar(consulta):  similitudes = vectores @ consulta   ->  ordenar  ->  top-k
# ```
#
# Truco importante: si **normalizamos** cada vector al guardarlo (largo = 1), la similitud
# coseno es solo el producto punto. Así una búsqueda es **una** multiplicación de matriz por
# vector, que numpy hace rapidísimo.

# %% [markdown]
# ## 2. Versión mínima con dos funciones
#
# Antes de escribir una clase, veámoslo con variables sueltas y vectores inventados de
# 2 dimensiones (así puedes hacer las cuentas mentalmente).

# %%
textos_demo = ["norte", "este", "noreste", "sur"]
vectores_demo = np.array([[0, 1], [1, 0], [1, 1], [0, -1]], dtype=np.float32)
vectores_demo = vectores_demo / np.linalg.norm(vectores_demo, axis=1, keepdims=True)

consulta = np.array([0.2, 1.0], dtype=np.float32)  # "casi norte, un poquito al este"
consulta = consulta / np.linalg.norm(consulta)

sims = vectores_demo @ consulta
for t, s in zip(textos_demo, sims):
    print(f"  similitud con {t:8s}: {s:+.3f}")
orden = np.argsort(-sims)
print("Top-2:", [textos_demo[i] for i in orden[:2]])

# %% [markdown]
# "norte" queda primero, "noreste" segundo y "sur" último (similitud negativa: dirección
# opuesta). Eso es todo lo que hace una búsqueda exacta.

# %% [markdown]
# ## 3. La clase `MiniBase`
#
# Ahora lo empaquetamos en una clase con:
#
# - `agregar(textos, vectores, metadatos=None)`: añade filas (se puede llamar varias veces).
# - `buscar(vector, k, filtro=None)`: devuelve los k más parecidos; `filtro` es un diccionario
#   como `{"fuente": "menu.md"}` para buscar solo entre las fichas que cumplen.
# - `guardar(ruta)` / `cargar(ruta)`: para no perder todo al cerrar Python.

# %%
class MiniBase:
    def __init__(self):
        self.textos: list[str] = []
        self.metadatos: list[dict] = []
        self.vectores: np.ndarray | None = None  # matriz (n, d) con filas normalizadas

    def __len__(self) -> int:
        return len(self.textos)

    def agregar(self, textos: list[str], vectores, metadatos: list[dict] | None = None):
        vectores = np.asarray(vectores, dtype=np.float32)
        if len(textos) != len(vectores):
            raise ValueError("Debe haber un vector por cada texto")
        vectores = vectores / np.linalg.norm(vectores, axis=1, keepdims=True)
        self.vectores = vectores if self.vectores is None else np.vstack([self.vectores, vectores])
        self.textos.extend(textos)
        self.metadatos.extend(metadatos or [{} for _ in textos])

    def buscar(self, vector, k: int = 3, filtro: dict | None = None) -> list[dict]:
        if not self.textos:
            return []
        q = np.asarray(vector, dtype=np.float32)
        q = q / np.linalg.norm(q)
        sims = self.vectores @ q  # una similitud por fila: ¡fuerza bruta!
        candidatos = np.arange(len(self.textos))
        if filtro:  # nos quedamos solo con las filas cuyos metadatos cumplen el filtro
            candidatos = np.array(
                [i for i in candidatos if all(self.metadatos[i].get(c) == v for c, v in filtro.items())],
                dtype=int,
            )
            if len(candidatos) == 0:
                return []
        mejores = candidatos[np.argsort(-sims[candidatos])[:k]]
        return [{"texto": self.textos[i], "score": float(sims[i]), **self.metadatos[i]} for i in mejores]

    def guardar(self, ruta):
        np.save(f"{ruta}.npy", self.vectores)
        with open(f"{ruta}.json", "w", encoding="utf-8") as f:
            json.dump({"textos": self.textos, "metadatos": self.metadatos}, f, ensure_ascii=False)

    @classmethod
    def cargar(cls, ruta) -> "MiniBase":
        base = cls()
        base.vectores = np.load(f"{ruta}.npy")
        with open(f"{ruta}.json", encoding="utf-8") as f:
            datos = json.load(f)
        base.textos, base.metadatos = datos["textos"], datos["metadatos"]
        return base


# %% [markdown]
# ## 4. Llenamos la base con datos de Nébula Café
#
# Usaremos dos fuentes:
#
# - Las 8 preguntas frecuentes (`preguntas_frecuentes.md`).
# - Algunas fichas de la carta (`menu.md`), copiadas tal cual del documento.

# %%
def cargar_faq() -> list[dict]:
    texto = (DIR_DOCUMENTOS / "preguntas_frecuentes.md").read_text(encoding="utf-8")
    fichas = []
    for bloque in texto.split("\n## ")[1:]:
        pregunta, _, respuesta = bloque.partition("\n")
        fichas.append({"texto": f"{pregunta.strip()}\n{respuesta.strip()}", "fuente": "preguntas_frecuentes.md"})
    return fichas


FICHAS_MENU = [
    "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Es la bebida más vendida de la cadena. Precio: $3.900.",
    "Eclipse: cold brew con agua tónica y piel de naranja, servido con hielo. Precio: $3.600.",
    "Polvo de Estrellas: latte con cacao, canela y chispas doradas comestibles. Precio: $3.700.",
    "Agujero Negro: doble espresso con un toque de chocolate amargo 85 %. Precio: $3.200.",
    "Chocolate caliente de la casa: $2.800",
    "Alfajor Lunar: alfajor de maicena con manjar y coco. $1.900.",
]

base = MiniBase()

faq = cargar_faq()
inicio = time.perf_counter()
base.agregar([f["texto"] for f in faq], embed([f["texto"] for f in faq]), [{"fuente": f["fuente"]} for f in faq])
base.agregar(FICHAS_MENU, embed(FICHAS_MENU), [{"fuente": "menu.md"} for _ in FICHAS_MENU])
print(f"Base con {len(base)} fichas, matriz de forma {base.vectores.shape} "
      f"(calcular los embeddings tardó {time.perf_counter() - inicio:.1f} s)")

# %% [markdown]
# ## 5. Buscar

# %%
def mostrar(resultados: list[dict]):
    for r in resultados:
        primera_linea = r["texto"].splitlines()[0][:70]
        print(f"   {r['score']:.3f}  [{r['fuente']}]  {primera_linea}")


for pregunta in ["Quiero algo frío y refrescante", "¿Puedo pagar con tarjeta?", "Algo dulce para acompañar"]:
    print(f"\nConsulta: {pregunta}")
    mostrar(base.buscar(embed(pregunta)[0], k=3))

# %% [markdown]
# ## 5b. ¿Qué tarda más: **embeber** o **buscar**?
#
# Cada búsqueda tiene dos pasos con costos que dependen de cosas **distintas**:
#
# ```
#  "¿Puedo pagar con tarjeta?" ──► [ embeber: Ollama + bge-m3 ] ──► vector ──► [ buscar: matriz @ vector ] ──► top-k
#                                    depende del MODELO (tamaño),       depende de N × d
#                                    los tokens, el lote y GPU/CPU     (cuántos vectores y dimensiones)
# ```
#
# Medimos los dos por separado. También comparamos embeber 14 textos **de a uno** (14 llamadas)
# contra **en lote** (1 llamada): mandar varios textos juntos aprovecha mejor la GPU.

# %%
pregunta = "¿Puedo pagar con tarjeta?"
embed(pregunta)  # calentamiento: la primera llamada carga el modelo en memoria y es más lenta

inicio = time.perf_counter()
q = embed(pregunta)[0]
ms_embeber = (time.perf_counter() - inicio) * 1000

inicio = time.perf_counter()
for _ in range(100):
    base.buscar(q, k=3)
ms_buscar = (time.perf_counter() - inicio) * 1000 / 100

N_FALSO = 100_000  # una base imaginaria mucho más grande, con vectores al azar (para medir tiempo)
grande = np.random.default_rng(0).standard_normal((N_FALSO, q.shape[0]), dtype=np.float32)
grande /= np.linalg.norm(grande, axis=1, keepdims=True)
q_norm = q / np.linalg.norm(q)
inicio = time.perf_counter()
for _ in range(10):
    np.argsort(-(grande @ q_norm))[:3]
ms_buscar_grande = (time.perf_counter() - inicio) * 1000 / 10
del grande

print(f"Embeber la consulta (1 texto, bge-m3):          {ms_embeber:8.1f} ms")
print(f"Buscar en tu MiniBase ({len(base)} vectores):            {ms_buscar:8.3f} ms")
print(f"Buscar en 100.000 vectores de {q.shape[0]} dims (numpy):  {ms_buscar_grande:8.1f} ms")

textos_menu = FICHAS_MENU + [f["texto"] for f in faq]
inicio = time.perf_counter()
for t in textos_menu:
    embed(t)
s_uno_a_uno = time.perf_counter() - inicio
inicio = time.perf_counter()
embed(textos_menu)
s_lote = time.perf_counter() - inicio
print(f"\nEmbeber {len(textos_menu)} textos de a uno: {s_uno_a_uno:.2f} s  |  en un solo lote: {s_lote:.2f} s")

# %% [markdown]
# **Qué observar:**
#
# - Con pocos vectores, **embeber la consulta tarda muchísimo más que buscarla** (milisegundos
#   contra microsegundos). Si tu buscador es lento, normalmente el culpable es el modelo, no la búsqueda.
# - Buscar en 100.000 vectores ya cuesta unos milisegundos: ese costo sí crece con N × d (lección 3).
# - En lote suele ir más rápido que de a uno: menos viajes a Ollama y la GPU trabaja con varios
#   textos a la vez. Un modelo más chico (por ejemplo `nomic-embed-text`, unas 4 veces más pequeño
#   que `bge-m3`) embebe más rápido; pero la dimensión de sus vectores es lo que fija el costo de **buscar**.

# %% [markdown]
# ## 6. Filtrar por metadatos
#
# Los **metadatos** (en Qdrant se llaman *payload*) permiten restringir la búsqueda. Por ejemplo,
# "Quiero algo gratis" mezcla fichas de la FAQ (wifi gratuito, eventos gratuitos) y de la carta.
# Si la persona está mirando la carta, solo nos interesan las fichas de `menu.md`:

# %%
q = embed("Quiero algo gratis")[0]
print("Sin filtro:")
mostrar(base.buscar(q, k=3))
print("Solo menu.md:")
mostrar(base.buscar(q, k=3, filtro={"fuente": "menu.md"}))

q = embed("Me gustan las estrellas")[0]
print("\nSin filtro:")
mostrar(base.buscar(q, k=3))
print("Solo preguntas_frecuentes.md:")
mostrar(base.buscar(q, k=3, filtro={"fuente": "preguntas_frecuentes.md"}))

# %% [markdown]
# Fíjate en que con filtro **siempre** obtienes k resultados que cumplen la condición: filtramos
# los candidatos **antes** de ordenar. Si primero sacaras el top-3 y luego filtraras, con
# "Me gustan las estrellas" te quedaría solo 1 resultado de la FAQ.

# %% [markdown]
# Nuestro filtro recorre **todas** las fichas en Python para ver cuáles cumplen. Con 14 fichas da
# igual; con 10 millones sería lentísimo. Las bases vectoriales tienen **índices de payload** para
# hacer esto de forma eficiente (lo verás en la lección 5).

# %% [markdown]
# ## 7. Guardar y cargar
#
# Si cierras Python, `base` desaparece. Hay que guardarla a mano:

# %%
ruta = DIR_SALIDAS / "n3_mini_base"
base.guardar(ruta)
recuperada = MiniBase.cargar(ruta)
print(f"Guardé y recuperé {len(recuperada)} fichas desde {ruta}.npy / .json")
mostrar(recuperada.buscar(embed("¿Hay internet?")[0], k=1))

# %% [markdown]
# ## 8. Los límites de tu mini base
#
# Funciona, ¡y entiendes cada línea! Pero piensa qué pasaría en una app real de Nébula Café:
#
# | Problema | Tu MiniBase | Una base vectorial (Qdrant) |
# |---|---|---|
# | Persistencia | Guardas/cargas archivos a mano | Guarda en disco automáticamente |
# | Filtros | Recorre todo en Python | Índices de payload, filtra mientras busca |
# | Actualizar / borrar | Sin ids: tienes que reconstruir la matriz | `set_payload`, `upsert`, `delete` por id |
# | Escala | Toda la matriz en RAM | Disco, cuantización, varios nodos |
# | Varias personas a la vez | Vive dentro de tu programa | Servidor con API REST/gRPC |
# | ANN | Fuerza bruta: compara con todo | Búsqueda aproximada (HNSW) |
#
# No te lo creas: lo comprobamos con **6 pruebas cortas** sobre tu MiniBase.

# %%
import urllib.request

from comun.config import QDRANT_URL

print("1. Persistir: si no guardas a mano, al 'reiniciar' (crear el objeto de nuevo) la base está vacía:",
      len(MiniBase()), "fichas")

metadatos_falsos = [{"fuente": "menu.md" if i % 2 else "faq.md"} for i in range(200_000)]
inicio = time.perf_counter()
cumplen = [i for i, m in enumerate(metadatos_falsos) if m.get("fuente") == "menu.md"]
print(f"2. Filtrar: revisar 200.000 metadatos en Python, uno por uno, tarda {(time.perf_counter() - inicio) * 1000:.0f} ms "
      "(y hay que hacerlo en CADA búsqueda)")

copia = MiniBase()
copia.agregar(FICHAS_MENU, embed(FICHAS_MENU))
copia.agregar(FICHAS_MENU[:1], embed(FICHAS_MENU[:1]))  # "actualizo" el Café Aurora... ¡y se duplica!
repetidos = [r["texto"][:25] for r in copia.buscar(embed("Café Aurora")[0], k=2)]
print(f"3. Actualizar: sin ids no puedo reemplazar; la base tiene {len(copia)} fichas y el top-2 trae {repetidos}")

bytes_por_vector = base.vectores.shape[1] * base.vectores.itemsize
print(f"4. Escalar: cada vector ocupa {bytes_por_vector} bytes; 1.000.000 de fichas = "
      f"{bytes_por_vector * 1_000_000 / 1e9:.1f} GB de RAM, todo dentro de este programa")

try:
    urllib.request.urlopen(f"{QDRANT_URL}/collections", timeout=3)
    qdrant = f"Qdrant, en cambio, responde en {QDRANT_URL} a cualquier programa"
except Exception:
    qdrant = f"Qdrant, en cambio, respondería en {QDRANT_URL} (ahora no está encendido)"
print(f"5. Concurrencia: tu MiniBase no tiene dirección de red; solo la usa este proceso. {qdrant}")

sims = base.vectores @ (q / np.linalg.norm(q))
print(f"6. ANN: cada búsqueda calcula {sims.shape[0]} similitudes, una por ficha: siempre todas (fuerza bruta)")

# %% [markdown]
# En la próxima lección vas a **medir** el problema de escala con números.
#
# > Lo que construiste es lo mismo que hace `comun.top_k` (búsqueda exacta). Desde la lección 4
# > usaremos Qdrant para no reinventar la rueda.

# %% [markdown]
# ## 🔎 Profundizar (opcional): ¿un vector es anónimo?
#
# Tu MiniBase guarda vectores. ¿Y si alguien se roba **solo** el archivo `.npy`, sin los textos?
# Un vector no se "descifra" con una fórmula, pero se puede **comparar**: quien tenga el mismo
# modelo puede embeber frases candidatas y ver cuál se parece más. Probémoslo con 72 candidatas.

# %%
import itertools

secreto = embed("El cliente Juan Pérez pidió un reembolso de $15.000")[0]  # imagina que solo tienes esto
nombres = ["Juan Pérez", "María González", "Pedro Soto", "Ana Rojas", "Luis Muñoz", "Carla Díaz"]
motivos = ["pidió un reembolso de", "pagó una cuenta de", "dejó una propina de"]
montos = ["$5.000", "$15.000", "$50.000", "$150.000"]
candidatas = [f"El cliente {n} {m} {x}" for n, m, x in itertools.product(nombres, motivos, montos)]
v_cand = embed(candidatas)
v_cand /= np.linalg.norm(v_cand, axis=1, keepdims=True)
sims_cand = v_cand @ (secreto / np.linalg.norm(secreto))
print(f"Comparo el vector 'secreto' con {len(candidatas)} frases candidatas. Las 3 más parecidas:")
for i in np.argsort(-sims_cand)[:3]:
    print(f"   {sims_cand[i]:.3f}  {candidatas[i]}")

# %% [markdown]
# El top-3 revela el nombre y el motivo (y la primera es la frase exacta). Hay métodos más
# potentes, como **vec2text** (Morris y otros, 2023), que reconstruyen buena parte del texto a
# partir del vector. Moraleja: **los embeddings no anonimizan**; protege tu base vectorial igual
# que protegerías los textos.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Agrega a la base las fichas de errores de la máquina (copia 2 o 3 códigos de
#    `maquina_vesta_3000.md`) con `{"fuente": "maquina_vesta_3000.md"}` y busca "la máquina no calienta".
# 2. Prueba `base.buscar(q, k=3, filtro={"fuente": "no_existe.md"})`. ¿Qué devuelve y por qué?
# 3. Llama dos veces a `base.agregar` con las mismas fichas del menú. ¿Qué pasa con los resultados?
#    (Pista: tu MiniBase no tiene ids, así que no sabe que son repetidas.)
# 4. En la sección 5b, cambia la consulta por un texto de 500 palabras. ¿Sube el tiempo de embeber?
#    ¿Y el de buscar? (Pista: buscar depende de N × d, no del largo del texto.)

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué normalizamos los vectores al guardarlos?
# 2. ¿Qué devuelve `self.vectores @ q` y de qué forma es?
# 3. Nombra dos razones por las que esta MiniBase no sirve para un millón de fichas.
#
# <details><summary>Ver respuestas</summary>
#
# 1. Porque así la similitud coseno es solo el producto punto, y buscar es una sola
#    multiplicación de matriz por vector.
# 2. Un arreglo con una similitud por cada fila guardada: forma `(n,)`.
# 3. Busca por fuerza bruta (compara con todas), vive en la RAM, filtra recorriendo todo en
#    Python, no tiene ids para actualizar o borrar, y no la pueden usar varias personas a la vez.
#
# </details>
