# %% [markdown]
# # Lección 4.1 · Cargar documentos (la ingesta)
#
# **Objetivo:** aprender a leer tus documentos (.md, .txt y .pdf) y dejarlos en una
# forma que el resto del pipeline RAG entienda: una lista de diccionarios
# `{"fuente": ..., "texto": ...}`.
#
# **Tiempo estimado:** 35 minutos.
#
# **Qué necesitas encendido:** nada para el camino principal. Las secciones 6 y 7 (codificación
# y el bloque opcional 🔎 Profundizar) usan Ollama con `bge-m3` si está encendido; si no, se saltan esa parte.
#
# Recuerda el mapa de un RAG:
#
# ```
#   documentos ──► CARGAR ──► trocear ──► embeddings ──► Qdrant
#                   (hoy)
#   pregunta ──► buscar en Qdrant ──► prompt con contexto ──► LLM ──► respuesta
# ```
#
# Si la carga falla (texto vacío, caracteres raros, páginas perdidas), todo lo
# que viene después falla también. Por eso empezamos aquí.

# %%
from pathlib import Path

from comun.config import DIR_DOCUMENTOS, DIR_SALIDAS

DIR_SALIDAS.mkdir(exist_ok=True)

print("Carpeta de documentos:", DIR_DOCUMENTOS)
print()
for ruta in sorted(DIR_DOCUMENTOS.iterdir()):
    print(f"  {ruta.name:28s} {ruta.stat().st_size:6d} bytes")

# %% [markdown]
# ## 1. Leer archivos de texto a mano
#
# Un `.md` (Markdown) o un `.txt` es texto plano. Leerlos es fácil con `pathlib`.
# Solo hay un detalle importante: **la codificación**. Nuestros documentos tienen
# tildes, eñes y signos como `°` o `$`. Si no dices `encoding="utf-8"`, Windows
# puede leerlos con otra codificación y verás cosas como `CafÃ©` en vez de `Café`.
#
# Vamos a escribir nuestra propia función de carga. Cada documento será un
# diccionario con dos claves:
#
# - `fuente`: el nombre del archivo (lo usaremos para **citar** de dónde sale cada dato).
# - `texto`: el contenido completo.

# %%
EXTENSIONES_TEXTO = {".md", ".txt"}


def cargar_documentos_a_mano(carpeta: Path) -> list[dict]:
    """Lee todos los .md y .txt de una carpeta (en orden alfabético)."""
    documentos = []
    for ruta in sorted(Path(carpeta).iterdir()):
        if ruta.suffix.lower() in EXTENSIONES_TEXTO:
            texto = ruta.read_text(encoding="utf-8")
            documentos.append({"fuente": ruta.name, "texto": texto})
    return documentos


docs = cargar_documentos_a_mano(DIR_DOCUMENTOS)
print(f"Cargué {len(docs)} documentos.\n")

# %% [markdown]
# ## 2. Mirar lo que cargaste (siempre)
#
# Un buen hábito: antes de seguir, mira **estadísticas** de lo que cargaste.
# Si un documento tiene 0 caracteres o muchísimos más de lo esperado, algo salió mal.
#
# Para estimar tokens usamos la regla aproximada del nivel 1: en español,
# **1 token ≈ 4 caracteres**. No es exacta, pero sirve para hacerse una idea.

# %%
print(f"{'fuente':28s} {'caracteres':>10s} {'líneas':>7s} {'secciones ##':>13s} {'~tokens':>8s}")
total_caracteres = 0
for d in docs:
    texto = d["texto"]
    secciones = sum(1 for linea in texto.splitlines() if linea.startswith("## "))
    total_caracteres += len(texto)
    print(f"{d['fuente']:28s} {len(texto):10d} {len(texto.splitlines()):7d} {secciones:13d} {len(texto) // 4:8d}")
print(f"\nTotal: {total_caracteres} caracteres, unos {total_caracteres // 4} tokens.")
print("Es un corpus pequeño a propósito: una empresa real tendría miles de páginas.")

# %% [markdown]
# Ahora mira **cómo es por dentro** un documento. Fíjate en la estructura Markdown:
# `#` es el título, `##` son secciones, `-` son listas. Esa estructura nos va a
# servir en la próxima lección para trocear de forma inteligente.

# %%
manual = next(d for d in docs if d["fuente"] == "maquina_vesta_3000.md")
print(manual["texto"][:700])
print("...")

# %% [markdown]
# ## 3. Un archivo .txt también vale
#
# Creamos una nota de texto de ejemplo en una carpeta de prueba (dentro de `salidas/`)
# y la cargamos con la misma función. Los `.txt` no tienen títulos `#`, así que
# para ellos solo tendremos el nombre del archivo como "sección".

# %%
carpeta_prueba = DIR_SALIDAS / "n4_documentos_prueba"
carpeta_prueba.mkdir(exist_ok=True)
(carpeta_prueba / "nota_turno.txt").write_text(
    "Nota para el turno de la tarde.\n\n"
    "Recuerda: los cambios de turno se piden en la app Constelación "
    "con al menos 48 horas de anticipación.\n",
    encoding="utf-8",
)
(carpeta_prueba / "imagen.png").write_bytes(b"no soy texto")  # este se debe ignorar

prueba = cargar_documentos_a_mano(carpeta_prueba)
for d in prueba:
    print(f"fuente={d['fuente']!r}  ->  {d['texto'][:60]!r}...")
print("\nEl .png se ignoró: solo cargamos extensiones de texto.")

# %% [markdown]
# ## 4. ¿Y los PDF?
#
# Un PDF **no** es texto plano: es un formato de "dibujo de página". Para sacar
# el texto necesitamos una librería, en este curso `pypdf`.
#
# Lo natural es leer un PDF **página por página** y guardar el número de página
# como metadato. Así, cuando el asistente cite un dato, podrá decir "página 2".
#
# Como no tenemos un PDF a mano, la siguiente celda **fabrica uno** de ejemplo.
# No necesitas entender esa función: solo escribe un PDF mínimo con dos páginas.

# %%
def crear_pdf_de_ejemplo(ruta: Path, paginas: list[list[str]]) -> None:
    """Escribe un PDF sencillo (fuente Helvetica, una línea de texto por elemento)."""
    objetos = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(len(paginas)))}] "
        f"/Count {len(paginas)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for i, lineas in enumerate(paginas):
        partes = ["BT /F1 12 Tf 72 740 Td 18 TL"]
        for linea in lineas:
            segura = linea.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            partes.append(f"({segura}) Tj T*")
        partes.append("ET")
        flujo = "\n".join(partes).encode("cp1252")
        objetos.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        objetos.append(b"<< /Length " + str(len(flujo)).encode() + b" >>\nstream\n" + flujo + b"\nendstream")
    salida = bytearray(b"%PDF-1.4\n")
    posiciones = []
    for numero, objeto in enumerate(objetos, start=1):
        posiciones.append(len(salida))
        salida += f"{numero} 0 obj\n".encode() + objeto + b"\nendobj\n"
    inicio_xref = len(salida)
    salida += f"xref\n0 {len(objetos) + 1}\n0000000000 65535 f \n".encode()
    for p in posiciones:
        salida += f"{p:010d} 00000 n \n".encode()
    salida += f"trailer\n<< /Size {len(objetos) + 1} /Root 1 0 R >>\nstartxref\n{inicio_xref}\n%%EOF\n".encode()
    ruta.write_bytes(bytes(salida))


ruta_pdf = carpeta_prueba / "ficha_sostenibilidad.pdf"
crear_pdf_de_ejemplo(
    ruta_pdf,
    [
        ["Ficha de sostenibilidad - Origen del café",
         "Altos del Huila (Colombia) aporta el 60 % del grano.",
         "Flor de Cajamarca (Perú) aporta el 40 %."],
        ["Ficha de sostenibilidad - Energía",
         "Los locales de Viña del Mar y Quilpué usan paneles solares desde 2025.",
         "La meta es ser carbono neutral en 2027."],
    ],
)
print("PDF de ejemplo creado en:", ruta_pdf)

# %% [markdown]
# Ahora lo leemos a mano con `pypdf`, página por página:

# %%
from pypdf import PdfReader

paginas_pdf = []
for numero, pagina in enumerate(PdfReader(str(ruta_pdf)).pages, start=1):
    texto = (pagina.extract_text() or "").strip()
    if texto:  # un PDF escaneado (solo imágenes) daría texto vacío
        paginas_pdf.append({"fuente": ruta_pdf.name, "seccion": f"página {numero}", "texto": texto})

for p in paginas_pdf:
    print(f"--- {p['fuente']} › {p['seccion']} ---")
    print(p["texto"])
    print()

# %% [markdown]
# Fíjate en tres cosas de los PDF en la vida real:
#
# 1. **Pierden estructura**: no hay `#` ni `##`; a veces los saltos de línea caen
#    en lugares raros o se juntan columnas.
# 2. **Un PDF escaneado** es una foto: `extract_text()` devuelve texto vacío.
#    Para esos se necesita OCR (fuera del alcance de este curso).
# 3. **La página es un metadato valioso** para citar ("ver página 2").
#
# ## 5. Esto ya está en `comun`
#
# Lo que acabas de escribir existe en la librería del curso como
# `comun.cargar_documentos` (para .md/.txt) y `comun.leer_pdf` (para PDF).
# Comprobemos que hacen lo mismo que nuestras versiones:

# %%
from comun import cargar_documentos, leer_pdf

iguales = cargar_documentos(DIR_DOCUMENTOS) == cargar_documentos_a_mano(DIR_DOCUMENTOS)
print("¿comun.cargar_documentos da lo mismo que nuestra versión?", iguales)
print("¿comun.leer_pdf da lo mismo que nuestra versión?", leer_pdf(ruta_pdf) == paginas_pdf)
print("\nDesde ahora usaremos las versiones de comun.")

# %% [markdown]
# ## 6. Si haces esto → pasa esto: leer con la codificación equivocada
#
# Un archivo en el disco no guarda "letras": guarda **bytes** (números de 0 a 255).
# La **codificación** es la tabla que dice qué letra es cada byte. En UTF-8 (la que
# usan nuestros documentos) la `é` ocupa **dos** bytes: `C3 A9`. En la tabla vieja
# de Windows (cp1252, casi igual a latin-1) cada byte es una letra: `C3` = `Ã` y
# `A9` = `©`. Por eso, si lees UTF-8 con la tabla equivocada, `é` se convierte en `Ã©`.
# A ese texto roto se le llama **mojibake** (palabra japonesa: "caracteres transformados").
#
# ```
#   "é" ──UTF-8──► bytes C3 A9 ──leídos como cp1252──► "Ã" + "©" = "Ã©"
# ```
#
# Hay dos errores típicos, con consecuencias distintas:
#
# | Si haces esto | Pasa esto |
# |---|---|
# | A) archivo UTF-8 leído como cp1252 (Windows sin `encoding=`) | `NÃ©bula CafÃ©` (se puede reparar) |
# | B) archivo guardado en latin-1 y leído como UTF-8 | error `UnicodeDecodeError`; con `errors="replace"` sale `N�bula` (la letra se **pierde**) |

# %%
texto_bien = (DIR_DOCUMENTOS / "menu.md").read_text(encoding="utf-8")
print("Bytes de 'é' en UTF-8:", "é".encode("utf-8").hex(" ").upper(), "| en latin-1:", "é".encode("latin-1").hex(" ").upper())

# A) UTF-8 leído como cp1252
texto_a = (DIR_DOCUMENTOS / "menu.md").read_bytes().decode("cp1252", errors="replace")
print("\nA) UTF-8 leído como cp1252  ->", texto_a.splitlines()[0])
print("   ¿Se puede reparar?        ->", texto_a.encode("cp1252").decode("utf-8").splitlines()[0])

# B) guardado en latin-1 y leído como UTF-8
carpeta_codificacion = DIR_SALIDAS / "n4_codificacion"  # aparte: no queremos que la sección 3 lo cargue
carpeta_codificacion.mkdir(exist_ok=True)
ruta_latin1 = carpeta_codificacion / "menu_latin1.md"
ruta_latin1.write_text(texto_bien, encoding="latin-1")
try:
    ruta_latin1.read_text(encoding="utf-8")
except UnicodeDecodeError as error:
    print("\nB) latin-1 leído como UTF-8 -> ERROR:", error)
texto_b = ruta_latin1.read_text(encoding="utf-8", errors="replace")
print("   con errors='replace'     ->", texto_b.splitlines()[0], " (la é ya no está: se perdió)")

# %% [markdown]
# ¿Y a la búsqueda le importa? Medimos con `bge-m3` (si Ollama está encendido):
#
# 1. el **coseno** entre la misma frase bien escrita y con mojibake;
# 2. el **top-3** de una pregunta de precios sobre todo el corpus, con el menú bien
#    leído y con el menú roto (caso A), calculado en memoria (sin Qdrant);
# 3. si una búsqueda **por palabra exacta** (como la del nivel 5) todavía encuentra "Café Aurora".

# %%
import urllib.request

import numpy as np

from comun.config import OLLAMA_URL


def ollama_disponible() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=3):
            return True
    except Exception:
        return False


frase = "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $3.900."
frase_rota = frase.encode("utf-8").decode("cp1252")
print("bien :", frase)
print("rota :", frase_rota)

if ollama_disponible():
    from comun import embed, normalizar, trocear_documentos

    v = normalizar(embed([frase, frase_rota]))
    print(f"\n1) coseno(bien, rota) = {v[0] @ v[1]:.3f}  (1.000 sería idéntico)")

    docs_bien = cargar_documentos(DIR_DOCUMENTOS)
    docs_rotos = [dict(d, texto=d["texto"].encode("utf-8").decode("cp1252")) if d["fuente"] == "menu.md" else d
                  for d in docs_bien]
    pregunta = "¿Cuánto cuesta el Café Aurora?"
    vq = normalizar(embed(pregunta))[0]
    print(f"\n2) Top-3 para: {pregunta}")
    for nombre, lista in [("menú bien leído", docs_bien), ("menú con mojibake", docs_rotos)]:
        trozos = trocear_documentos(lista)
        sims = normalizar(embed([t["texto"] for t in trozos])) @ vq
        top = np.argsort(-sims)[:3]
        print(f"   {nombre}:")
        for i in top:
            print(f"     {sims[i]:.3f}  {trozos[i]['fuente']} › {trozos[i]['seccion']}")
    trozo_roto = next(t for t in trocear_documentos(docs_rotos) if "Aurora" in t["texto"])
    print("\n3) ¿'Café Aurora' aparece tal cual en el trozo roto?", "Café Aurora" in trozo_roto["texto"])
    print("   Esto es lo que leería el LLM (y citaría al usuario):", trozo_roto["texto"].splitlines()[0])
else:
    print("\n(Parte con embeddings saltada: Ollama no responde.)")

# %% [markdown]
# Lo que muestran las cifras (con `bge-m3` el coseno bien/roto da ≈ 0.98):
#
# - **El embedding aguanta bastante**: `bge-m3` vio mucho mojibake en internet y el
#   vector casi no cambia. El trozo correcto sigue primero, pero con un score algo
#   menor, y los puestos de abajo pueden cambiar.
# - **Lo demás se rompe**: la búsqueda por palabras exactas ya no encuentra
#   "Café", la sección se llama `CafÃ©s clÃ¡sicos`, y el LLM lee y **cita** texto
#   basura. Con el caso B es peor: la letra se perdió y no hay forma de recuperarla.
#
# Moraleja: **siempre** `encoding="utf-8"` y, si recibes archivos de otros, revisa
# que no aparezcan `Ã` ni `�` antes de indexar (un `"Ã" in texto` basta como alarma).
#
# ## 7. 🔎 Profundizar (opcional): un PDF "de verdad"
#
# El PDF de la sección 4 era fácil: una columna, sin adornos. Los PDF reales (boletines,
# manuales, papers) traen tres trampas:
#
# 1. **Dos columnas**: el PDF guarda el texto por posición en la página; si el
#    extractor lee de izquierda a derecha **por renglón**, mezcla las dos columnas.
# 2. **Encabezado y pie repetidos** ("Boletín interno 2026", "Página 1 de 3") en
#    todas las páginas: ruido que termina dentro de los trozos.
# 3. **Guiones de corte de línea**: `mo-` + `lienda` en vez de `molienda`. El
#    buscador por palabras ya no encuentra "molienda".
#
# Fabricamos un boletín de 3 páginas con esas tres trampas y lo leemos tal cual.

# %%
def crear_pdf_posicionado(ruta: Path, paginas: list[list[tuple[float, float, str]]]) -> None:
    """Como crear_pdf_de_ejemplo, pero cada línea va en una posición (x, y) de la página."""
    objetos = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(len(paginas)))}] "
        f"/Count {len(paginas)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for i, lineas in enumerate(paginas):
        partes = []
        for x, y, linea in lineas:
            segura = linea.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            partes.append(f"BT /F1 10 Tf {x} {y} Td ({segura}) Tj ET")
        flujo = "\n".join(partes).encode("cp1252")
        objetos.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        objetos.append(b"<< /Length " + str(len(flujo)).encode() + b" >>\nstream\n" + flujo + b"\nendstream")
    salida = bytearray(b"%PDF-1.4\n")
    posiciones = []
    for numero, objeto in enumerate(objetos, start=1):
        posiciones.append(len(salida))
        salida += f"{numero} 0 obj\n".encode() + objeto + b"\nendobj\n"
    inicio_xref = len(salida)
    salida += f"xref\n0 {len(objetos) + 1}\n0000000000 65535 f \n".encode()
    for p in posiciones:
        salida += f"{p:010d} 00000 n \n".encode()
    salida += f"trailer\n<< /Size {len(objetos) + 1} /Root 1 0 R >>\nstartxref\n{inicio_xref}\n%%EOF\n".encode()
    ruta.write_bytes(bytes(salida))


ENCABEZADO = "Nébula Café - Boletín interno 2026"
columna_izq = [
    ["Nueva molienda", "Desde marzo cambiamos la mo-", "lienda del espresso a 7 en la",
     "escala de la Vesta 3000. El", "barista revisa el tiempo de", "extracción cada mañana."],
    ["Turnos de verano", "En enero y febrero los turnos", "de la tarde terminan a las",
     "21:00. Los cambios se piden", "en la app Constelación con 48", "horas de anticipación."],
    ["Reciclaje", "Los vasos compostables van al", "contenedor verde. Las cápsulas",
     "de leche vegetal se enjuagan", "antes de ir al contenedor ama-", "rillo."],
]
columna_der = [
    ["Café del mes", "El Café Aurora sigue siendo la", "bebida más vendida. Este mes",
     "probamos una versión fría con", "cardamomo y miel de ulmo, a", "partir de abril en todos los locales."],
    ["Capacitación", "Todo el personal nuevo debe", "completar el curso de alérgenos",
     "antes de su primer turno en ba-", "rra. El curso dura 3 horas y", "se rinde en la app."],
    ["Energía", "Los locales de Viña del Mar y", "Quilpué ya funcionan con pane-",
     "les solares. La meta es ser", "carbono neutral en 2027.", ""],
]
paginas_boletin = []
for p in range(3):
    lineas = [(72, 750, ENCABEZADO)]
    for k, (izq, der) in enumerate(zip(columna_izq[p], columna_der[p])):
        lineas.append((72, 700 - 14 * k, izq))
        if der:
            lineas.append((320, 700 - 14 * k, der))
    lineas.append((260, 40, f"Página {p + 1} de 3"))
    paginas_boletin.append(lineas)

ruta_boletin = carpeta_prueba / "boletin_dos_columnas.pdf"
crear_pdf_posicionado(ruta_boletin, paginas_boletin)
lector = PdfReader(str(ruta_boletin))
crudo = [pagina.extract_text() for pagina in lector.pages]
print("TEXTO CRUDO de la página 1 (así lo devuelve extract_text):\n")
print(crudo[0])

# %% [markdown]
# Mira el renglón `Desde marzo cambiamos la mo- El Café Aurora sigue siendo la`: las
# dos columnas quedaron **entrelazadas** renglón por renglón, y la palabra
# `molienda` quedó partida en `mo-` … `lienda`. Además, cada página trae el
# encabezado y el número de página.
#
# La limpieza, paso a paso (nada de magia):
#
# 1. `extract_text(visitor_text=...)` nos deja ver **cada pedazo de texto con su
#    posición** (x, y) en la página.
# 2. Una línea que aparece en **2 o más páginas** (cambiando los números por `#`)
#    es encabezado o pie: se descarta.
# 3. Se separa por columna (x a la izquierda o a la derecha de la mitad de la página)
#    y se ordena de arriba abajo dentro de cada columna.
# 4. Se unen los guiones de fin de línea: `mo-\nlienda` → `molienda`.

# %%
import re
from collections import Counter


def piezas_con_posicion(pagina) -> list[tuple[float, float, str]]:
    piezas = []

    def visitante(texto, cm, tm, dict_fuente, tamano_fuente):
        if texto.strip():
            piezas.append((tm[4], tm[5], texto.strip()))  # tm[4], tm[5] = posición x, y

    pagina.extract_text(visitor_text=visitante)
    return piezas


def sin_numeros(linea: str) -> str:
    return re.sub(r"\d+", "#", linea)


def limpiar_pdf(lector: PdfReader, ancho: float = 612) -> tuple[list[str], set[str]]:
    por_pagina = [piezas_con_posicion(p) for p in lector.pages]
    veces = Counter(sin_numeros(t) for piezas in por_pagina for t in {pz[2] for pz in piezas})
    repetidas = {linea for linea, n in veces.items() if n >= 2}
    paginas_limpias = []
    for piezas in por_pagina:
        columnas = [[], []]
        for x, y, t in piezas:
            if sin_numeros(t) not in repetidas:
                columnas[0 if x < ancho / 2 else 1].append((-y, t))
        bloques = ["\n".join(t for _, t in sorted(col)) for col in columnas if col]
        texto = "\n\n".join(bloques)  # una línea en blanco entre columnas
        paginas_limpias.append(re.sub(r"(\w)-\n(\w)", r"\1\2", texto))
    return paginas_limpias, repetidas


limpio, repetidas = limpiar_pdf(lector)
print("Líneas repetidas detectadas (encabezado/pie):", repetidas)
print("\nTEXTO LIMPIO de la página 1:\n")
print(limpio[0])

# %% [markdown]
# Ahora el antes y después en números: troceamos el boletín completo en trozos de
# ~150 caracteres y contamos cuántos trozos llevan encabezado o pie, qué parte del
# texto es ese ruido y si la frase "cambiamos la molienda" se puede encontrar tal cual.

# %%
from comun import trocear


def caracteres_de_ruido(trozo: str) -> int:
    return sum(len(linea) for linea in trozo.splitlines() if sin_numeros(linea.strip()) in repetidas)


def medir(nombre: str, paginas: list[str]) -> None:
    trozos = trocear("\n\n".join(paginas), tamano=150, solapamiento=0)
    con_ruido = sum(caracteres_de_ruido(t) > 0 for t in trozos)
    pct_ruido = 100 * sum(caracteres_de_ruido(t) for t in trozos) / sum(len(t) for t in trozos)
    encuentra = any("cambiamos la molienda" in t for t in trozos)
    mezcla = any("mo- El Café" in t for t in trozos)
    print(f"{nombre:7s} {len(trozos):2d} trozos · {con_ruido} con encabezado/pie ({pct_ruido:4.1f} % del texto es ruido) · "
          f"¿encuentra 'cambiamos la molienda'? {'SÍ' if encuentra else 'NO'} · ¿columnas mezcladas? "
          f"{'SÍ' if mezcla else 'NO'}")


medir("crudo", crudo)
medir("limpio", limpio)
if ollama_disponible():
    pregunta = "¿A qué número se cambió la molienda del espresso?"
    v = normalizar(embed([pregunta, crudo[0], limpio[0]]))
    print(f"\nCoseno con '{pregunta}':  página 1 cruda {v[0] @ v[1]:.3f}  ·  página 1 limpia {v[0] @ v[2]:.3f}")

# %% [markdown]
# Con el texto limpio desaparecen el encabezado y el pie de los trozos, las columnas
# no se mezclan y "molienda" vuelve a ser una palabra (con `bge-m3` el coseno de la
# pregunta con la página sube de ≈ 0.60 a ≈ 0.65). En PDFs de verdad la detección de
# columnas es más difícil (tablas, imágenes, tres columnas); herramientas como
# `pypdf` en modo `extraction_mode="layout"`, `pdfplumber` o un OCR con análisis de
# diseño hacen este trabajo, pero la idea es la misma: **mira el texto extraído
# antes de trocearlo**.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Quita `encoding="utf-8"` en `cargar_documentos_a_mano` y vuelve a imprimir el
#    manual. ¿Ves caracteres raros? (Depende de la configuración de tu Windows.)
# 2. Agrega una tercera página al PDF de ejemplo con otra información de
#    `sostenibilidad.md` y comprueba que `leer_pdf` la devuelve como "página 3".
# 3. Copia un PDF tuyo a `salidas/n4_documentos_prueba/` y léelo con `leer_pdf`.
#    ¿El texto sale limpio o con saltos raros?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué guardamos el nombre del archivo (`fuente`) junto al texto?
# 2. ¿Por qué conviene leer un PDF página por página y no todo junto?
# 3. Un PDF devuelve texto vacío en todas sus páginas. ¿Qué es lo más probable?
#
# <details><summary>Respuestas</summary>
#
# 1. Para poder citar de dónde sale cada dato y, más adelante, filtrar por documento.
# 2. Porque el número de página queda como metadato (sirve para citar) y cada página
#    es una unidad manejable.
# 3. Que es un PDF escaneado (imágenes): no tiene texto que extraer; haría falta OCR.
#
# </details>
