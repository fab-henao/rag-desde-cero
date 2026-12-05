# %% [markdown]
# # Lección 1 · Palabras vs. significado: tu primer buscador semántico
#
# **Objetivo:** construir dos buscadores sobre las preguntas frecuentes de Nébula Café
# (uno por palabras y otro por significado), compararlos y entender qué es el **top-k**.
#
# **Tiempo estimado:** 35 minutos.
#
# **Necesitas encendido:** Ollama con el modelo de embeddings `bge-m3`.
#
# Recuerda: en VS Code puedes ejecutar celda a celda con **Run Cell** (o `Shift+Enter`).

# %%
import re
import unicodedata
import urllib.request

import matplotlib.pyplot as plt
import numpy as np

from comun import embed, modelos_instalados
from comun.config import DIR_DOCUMENTOS, DIR_SALIDAS, MODELO_EMBEDDINGS, OLLAMA_URL


def comprobar_ollama():
    """Verifica que Ollama responde y que el modelo de embeddings está descargado."""
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=3)
    except Exception:
        raise SystemExit(
            f"No encuentro Ollama en {OLLAMA_URL}. Abre la aplicación de Ollama "
            "(o ejecuta `ollama serve`) y vuelve a correr esta lección."
        )
    if not any(m.startswith(MODELO_EMBEDDINGS) for m in modelos_instalados()):
        raise SystemExit(f"Falta el modelo {MODELO_EMBEDDINGS}. Descárgalo con: ollama pull {MODELO_EMBEDDINGS}")
    print(f"[OK] Ollama responde y tiene el modelo {MODELO_EMBEDDINGS}.")


comprobar_ollama()
DIR_SALIDAS.mkdir(exist_ok=True)

# %% [markdown]
# ## 1. Las fichas: las preguntas frecuentes de Nébula Café
#
# El archivo `datos/documentos/preguntas_frecuentes.md` tiene 8 preguntas, cada una con su
# título `## ...` y su respuesta. Cada pregunta + respuesta será una **ficha** donde buscar.
#
# (Separar documentos en trozos bien hechos es todo un arte: lo aprenderás en el nivel 4.
# Aquí la FAQ ya viene "troceada" de forma natural.)

# %%
def cargar_faq() -> list[dict]:
    """Lee la FAQ y devuelve una ficha por cada sección '## pregunta'."""
    texto = (DIR_DOCUMENTOS / "preguntas_frecuentes.md").read_text(encoding="utf-8")
    fichas = []
    for bloque in texto.split("\n## ")[1:]:
        pregunta, _, respuesta = bloque.partition("\n")
        fichas.append({"pregunta": pregunta.strip(), "respuesta": respuesta.strip()})
    return fichas


fichas = cargar_faq()
textos = [f"{f['pregunta']}\n{f['respuesta']}" for f in fichas]
print(f"Tengo {len(fichas)} fichas:")
for i, f in enumerate(fichas):
    print(f"  [{i}] {f['pregunta']}")

# %% [markdown]
# ## 2. Buscador por palabras clave
#
# La idea más simple: contar cuántas palabras comparte la consulta con cada ficha.
#
# 1. Pasamos todo a minúsculas y quitamos tildes (para que "Qué" y "que" sean iguales).
# 2. Quitamos palabras vacías que aparecen en todas partes ("el", "de", "puedo"...).
# 3. Puntaje = número de palabras en común. Ordenamos de mayor a menor.

# %%
PALABRAS_VACIAS = {
    "a", "al", "con", "de", "del", "el", "en", "es", "la", "las", "lo", "los", "mi", "o", "para",
    "por", "que", "se", "su", "un", "una", "y", "hay", "puedo", "cual", "como", "donde", "cuanto", "cuantos",
}


def palabras(texto: str) -> set[str]:
    """Conjunto de palabras en minúsculas, sin tildes y sin palabras vacías."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", texto)) - PALABRAS_VACIAS


def puntajes_palabras(consulta: str, textos: list[str]) -> list[int]:
    """Cuántas palabras comparte la consulta con cada texto."""
    q = palabras(consulta)
    return [len(q & palabras(t)) for t in textos]


print("Palabras de la consulta:", palabras("¿Puedo llevar a mi perro?"))
print("Palabras de la ficha 0 :", sorted(palabras(textos[0]))[:12], "...")

# %% [markdown]
# Fíjate: la ficha de mascotas dice `perros` (plural) y `mascota`, pero nunca `perro`.
# Para el buscador por palabras, son palabras distintas.

# %% [markdown]
# ## 3. Buscador semántico
#
# Ahora usamos lo del nivel 2: convertimos cada ficha en un embedding **una sola vez** y, para
# cada consulta, calculamos su embedding y la similitud coseno con todas las fichas.
#
# Como normalizamos los vectores (largo 1), la similitud coseno es solo un producto punto, y
# `matriz @ consulta` nos da **todas** las similitudes de una vez.

# %%
vectores = embed(textos)  # (8, 1024): una fila por ficha
vectores_norm = vectores / np.linalg.norm(vectores, axis=1, keepdims=True)
print("Forma de la matriz de vectores:", vectores.shape)


def puntajes_semanticos(consulta: str) -> np.ndarray:
    """Similitud coseno entre la consulta y cada ficha."""
    q = embed(consulta)[0]
    q = q / np.linalg.norm(q)
    return vectores_norm @ q


# %% [markdown]
# ## 4. El top-k
#
# Buscar es **ordenar** todas las fichas por puntaje y quedarse con las **k** primeras.
# `np.argsort(-puntajes)` devuelve los índices de mayor a menor puntaje.

# %%
def top_k(puntajes, k: int = 3) -> list[tuple[int, float]]:
    puntajes = np.asarray(puntajes, dtype=float)
    orden = np.argsort(-puntajes, kind="stable")[:k]
    return [(int(i), float(puntajes[i])) for i in orden]


def comparar(consulta: str, k: int = 3):
    print(f"\nConsulta: {consulta}")
    por_palabras = puntajes_palabras(consulta, textos)
    print("  Por palabras:")
    if max(por_palabras) == 0:
        print("    (ninguna ficha comparte palabras con la consulta)")
    else:
        for i, p in top_k(por_palabras, k):
            if p > 0:
                print(f"    {int(p)} palabra(s) en común -> {fichas[i]['pregunta']}")
    print("  Semántica:")
    for i, s in top_k(puntajes_semanticos(consulta), k):
        print(f"    similitud {s:.3f} -> {fichas[i]['pregunta']}")


comparar("¿Puedo llevar a mi perro?")
comparar("¿Dónde encuentro la contraseña de internet?")
comparar("¿Cuántos puntos necesito para una bebida gratis?")

# %% [markdown]
# **Qué observar:**
#
# - Con "perro" el buscador por palabras **se equivoca**: elige "¿Los locales son accesibles?"
#   solo porque esa ficha contiene "llevar" ("el equipo puede llevar el pedido"). Coincidir en
#   una palabra no significa hablar de lo mismo. El semántico pone "¿Puedo ir con mi mascota?"
#   arriba, con bastante ventaja.
# - "Contraseña de internet" no comparte palabras con "La clave viene impresa en el ticket",
#   pero significa lo mismo que "clave del wifi".
# - "Puntos" no aparece en la FAQ (allí se llaman **órbitas**: con 50 órbitas se canjea una
#   bebida clásica gratis), pero el significado lleva a la ficha del programa de fidelidad.

# %% [markdown]
# ## 5. Cuándo ganan las palabras (y cuándo se equivoca la semántica)
#
# La búsqueda semántica **no es magia**. Probemos dos consultas más:

# %%
comparar("Hay wifi gratis")
comparar("¿Puedo ir en silla de ruedas?")

# %% [markdown]
# - Si la consulta usa **las mismas palabras** que el documento ("wifi"), las dos técnicas
#   aciertan. Las palabras clave son excelentes con códigos exactos (`E-47`, `NB-2207`) y
#   nombres propios.
# - Con "silla de ruedas" mira el orden semántico con atención: la ficha correcta es
#   "¿Los locales son accesibles?". Si no sale primera, es porque "¿Puedo ir...?" se parece
#   mucho a "¿Puedo ir con mi mascota?". Los embeddings capturan significado, pero también
#   se dejan llevar por la forma de la frase. Por eso se suele pedir **k > 1**.

# %% [markdown]
# ### 5b. Un marcador justo: códigos vs. paráfrasis
#
# Para comparar en serio, sumamos a las 8 fichas de la FAQ las fichas del manual de la máquina
# (`maquina_vesta_3000.md`): los 5 **códigos de error** (E-12, E-21, E-34, E-47, E-58) y la ficha
# del **servicio técnico** (con el código de cliente NB-2207). Luego lanzamos dos tipos de consulta:
#
# - **Con código**: escriben el código tal cual ("E-47", "NB-2207"...). Incluimos "E-48", que
#   **no existe**: lo correcto sería no devolver nada.
# - **Paráfrasis**: dicen lo mismo con otras palabras ("la máquina dice que le falta agua").
#
# Para cada consulta anotamos si la ficha correcta salió **primera (top-1)** y si salió entre las
# **3 primeras (top-3)**.

# %%
def cargar_fichas_maquina() -> list[dict]:
    """Una ficha por código de error del manual + la ficha del servicio técnico."""
    texto = (DIR_DOCUMENTOS / "maquina_vesta_3000.md").read_text(encoding="utf-8")
    fichas_m = []
    for linea in texto.splitlines():
        m = re.match(r"- \*\*(E-\d+)\*\*: (.*)", linea)
        if m:
            fichas_m.append({"pregunta": m.group(1), "respuesta": m.group(2)})
    servicio = texto.split("## Servicio técnico")[1].strip()
    fichas_m.append({"pregunta": "Servicio técnico", "respuesta": servicio})
    return fichas_m


fichas_ext = fichas + cargar_fichas_maquina()
textos_ext = [f"{f['pregunta']}\n{f['respuesta']}" for f in fichas_ext]
vectores_ext = embed(textos_ext)
vectores_ext /= np.linalg.norm(vectores_ext, axis=1, keepdims=True)
titulos = [f["pregunta"] for f in fichas_ext]
print(f"Ahora hay {len(fichas_ext)} fichas: 8 de la FAQ + {len(fichas_ext) - 8} de la máquina.")

# (tipo, consulta, título de la ficha correcta; None = no existe ninguna correcta)
CONSULTAS = [
    ("código", "E-47", "E-47"),
    ("código", "¿Qué significa el error E-21?", "E-21"),
    ("código", "La pantalla muestra E-34", "E-34"),
    ("código", "NB-2207", "Servicio técnico"),
    ("código", "E-48", None),
    ("paráfrasis", "¿Puedo llevar a mi perro?", "¿Puedo ir con mi mascota?"),
    ("paráfrasis", "¿Dónde encuentro la contraseña de internet?", "¿Hay wifi?"),
    ("paráfrasis", "La máquina dice que le falta agua", "E-21"),
    ("paráfrasis", "La cafetera no calienta bien", "E-12"),
    ("paráfrasis", "¿A quién llamo si la máquina se rompe?", "Servicio técnico"),
]

marcador = {}
print(f"\n{'tipo':11s} {'consulta':45s} | {'palabras top-3':38s} | semántica top-3 (similitud)")
for tipo, consulta, correcta in CONSULTAS:
    pp = puntajes_palabras(consulta, textos_ext)
    top_p = [titulos[i] for i, p in top_k(pp, 3) if p > 0]  # solo las que comparten alguna palabra
    q = embed(consulta)[0]
    sims = vectores_ext @ (q / np.linalg.norm(q))
    top_s = [(titulos[i], s) for i, s in top_k(sims, 3)]
    if correcta is None:  # lo correcto es no devolver nada
        acierto_p = (len(top_p) == 0, len(top_p) == 0)
        acierto_s = (False, False)  # el top-k semántico SIEMPRE devuelve algo
    else:
        acierto_p = (top_p[:1] == [correcta], correcta in top_p)
        acierto_s = (top_s[0][0] == correcta, correcta in [t for t, _ in top_s])
    for buscador, acierto in [("palabras", acierto_p), ("semántica", acierto_s)]:
        fila = marcador.setdefault((tipo, buscador), [0, 0, 0])
        fila[0] += acierto[0]
        fila[1] += acierto[1]
        fila[2] += 1
    marca = lambda ok: "✓" if ok else "✗"
    txt_p = ", ".join(t[:12] for t in top_p) or "(nada)"
    txt_s = ", ".join(f"{t[:12]} {s:.2f}" for t, s in top_s)
    print(f"{tipo:11s} {consulta[:45]:45s} | {marca(acierto_p[0])} {txt_p[:36]:36s} | {marca(acierto_s[0])} {txt_s}")

print("\nAciertos por tipo de consulta:")
print(f"  {'tipo':11s} {'buscador':10s} {'top-1':>6s} {'top-3':>6s}")
for (tipo, buscador), (t1, t3, total) in marcador.items():
    print(f"  {tipo:11s} {buscador:10s} {t1:>3d}/{total} {t3:>3d}/{total}")

# %% [markdown]
# **Qué observar:**
#
# - **Paráfrasis:** la semántica gana con claridad. Las palabras fallan porque "perro", "contraseña"
#   o "calienta" no aparecen escritas en la ficha correcta (o aparecen otras palabras sueltas en
#   fichas equivocadas).
# - **Códigos:** `bge-m3` suele encontrar el código correcto, pero mira las similitudes: la
#   correcta gana por **muy poco** (por ejemplo E-47 contra E-34), porque para el modelo todos los
#   códigos "E-algo" se parecen. Las palabras dan una coincidencia **exacta** o nada.
# - **"E-48" no existe:** las palabras no devuelven nada (¡correcto!); la semántica devuelve igual
#   3 códigos "parecidos" con similitud decente. Es peligroso: un barista podría seguir las
#   instrucciones de otro error.
# - Fíjate también en "¿Qué significa el error E-21?": las palabras empatan E-12 y E-21 (las dos
#   tienen una palabra en común: "error" o "e-21") y el desempate por posición elige mal.
#
# Moraleja: cada técnica tiene su terreno. En el nivel 5 las combinarás (**búsqueda híbrida**).

# %% [markdown]
# ## 6. El top-k siempre devuelve algo
#
# ¿Qué pasa si preguntamos algo que **no está** en la FAQ?

# %%
comparar("¿Cuál es la capital de Francia?")
sims_fuera = puntajes_semanticos("¿Cuál es la capital de Francia?")
sims_dentro = puntajes_semanticos("¿Puedo llevar a mi perro?")
print(f"\nMejor similitud con una pregunta FUERA de la FAQ: {sims_fuera.max():.3f}")
print(f"Mejor similitud con una pregunta DENTRO de la FAQ: {sims_dentro.max():.3f}")
print("El top-k devolvió resultados igual: por eso conviene mirar el puntaje (o usar un umbral).")

# %% [markdown]
# ## 7. Un gráfico para verlo de un vistazo
#
# Comparamos los puntajes de cada ficha para "¿Puedo llevar a mi perro?" con los dos buscadores.

# %%
consulta = "¿Puedo llevar a mi perro?"
etiquetas = [f["pregunta"][:32] for f in fichas]
fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
ejes[0].barh(etiquetas, puntajes_palabras(consulta, textos), color="#c08552")
ejes[0].set_title("Por palabras (coincidencias)")
ejes[1].barh(etiquetas, puntajes_semanticos(consulta), color="#4b6cb7")
ejes[1].set_title("Semántica (similitud coseno)")
ejes[0].invert_yaxis()
fig.suptitle(f"Consulta: {consulta}")
fig.tight_layout()
ruta = DIR_SALIDAS / "n3_01_palabras_vs_significado.png"
fig.savefig(ruta, dpi=110)
print("Gráfico guardado en", ruta)
plt.show()

# %% [markdown]
# ## Resumen
#
# - **Por palabras**: rápido y exacto con códigos y nombres, pero ciego a sinónimos y plurales.
# - **Semántica**: entiende el significado, aunque a veces se confunde con frases de forma parecida.
# - **top-k**: ordenar por puntaje y quedarse con los k mejores. Siempre devuelve k resultados.
#
# Hasta ahora buscamos entre **8** fichas. ¿Y si fueran 8 millones? Eso es lo que vas a
# explorar en las próximas lecciones.
#
# > En `comun` ya tienes `top_k(consulta, vectores, k)` (búsqueda exacta, la del nivel 2), y en
# > la lección 4 empezarás a usar Qdrant para hacer esto mismo a lo grande.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Agrega tus propias consultas a `comparar(...)`: por ejemplo "¿Puedo apartar una mesa para
#    mi cumpleaños?" o "¿Hay enchufes para cargar el notebook?". ¿Cuál acierta cada buscador?
# 2. Quita `"puedo"` de `PALABRAS_VACIAS` y vuelve a probar "¿Puedo ir en silla de ruedas?".
#    ¿Mejora o empeora la búsqueda por palabras?
# 3. Cambia `k=3` por `k=1` en `comparar`. ¿Qué pierdes?
# 4. Busca solo con el título de cada ficha (`textos = [f["pregunta"] for f in fichas]`) y
#    recalcula `vectores`. ¿Cambian las similitudes?

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué el buscador por palabras no encuentra "perro" en la ficha de mascotas?
# 2. ¿Qué significa pedir el top-3?
# 3. Da un ejemplo de consulta donde preferirías la búsqueda por palabras.
#
# <details><summary>Ver respuestas</summary>
#
# 1. Porque compara palabras exactas: la ficha dice "perros" y "mascota", y para la
#    computadora son palabras distintas a "perro".
# 2. Ordenar todas las fichas por similitud con la consulta y quedarse con las 3 más parecidas.
# 3. Un código exacto como "E-47" o "NB-2207": quieres ese código, no uno "parecido".
#
# </details>
