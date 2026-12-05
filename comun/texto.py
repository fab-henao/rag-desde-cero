"""Cargar documentos y dividirlos en trozos (chunking). Lo construyes en el nivel 4."""
import re
import unicodedata
from pathlib import Path

from .config import DIR_DOCUMENTOS


def cargar_documentos(directorio: Path | str = DIR_DOCUMENTOS) -> list[dict]:
    """Lee todos los .md y .txt de una carpeta. Devuelve [{"fuente": nombre, "texto": contenido}]."""
    directorio = Path(directorio)
    docs = []
    for ruta in sorted(directorio.iterdir()):
        if ruta.suffix.lower() in {".md", ".txt"}:
            docs.append({"fuente": ruta.name, "texto": ruta.read_text(encoding="utf-8")})
    return docs


def leer_pdf(ruta: Path | str) -> list[dict]:
    """Lee un PDF página a página. Devuelve [{"fuente", "seccion": "página N", "texto"}]."""
    from pypdf import PdfReader

    ruta = Path(ruta)
    paginas = []
    for n, pagina in enumerate(PdfReader(str(ruta)).pages, start=1):
        texto = (pagina.extract_text() or "").strip()
        if texto:
            paginas.append({"fuente": ruta.name, "seccion": f"página {n}", "texto": texto})
    return paginas


def _cortar_largo(texto: str, tamano: int, solapamiento: int) -> list[str]:
    """Corta un texto muy largo en ventanas de `tamano` caracteres, sin partir palabras."""
    piezas, inicio = [], 0
    while inicio < len(texto):
        fin = min(inicio + tamano, len(texto))
        if fin < len(texto):
            espacio = texto.rfind(" ", inicio, fin)
            if espacio > inicio:
                fin = espacio
        piezas.append(texto[inicio:fin].strip())
        if fin >= len(texto):
            break
        siguiente = max(fin - solapamiento, inicio + 1)
        espacio = texto.find(" ", siguiente, fin)
        inicio = espacio + 1 if espacio != -1 else siguiente
    return [p for p in piezas if p]


def trocear(texto: str, tamano: int = 600, solapamiento: int = 100) -> list[str]:
    """Divide un texto en trozos de ~`tamano` caracteres respetando párrafos.

    - Junta párrafos mientras quepan en `tamano`.
    - Si un párrafo solo ya es demasiado largo, lo corta en ventanas.
    - Cada trozo nuevo arrastra los últimos ~`solapamiento` caracteres del anterior
      para no perder el contexto que queda justo en el borde.
    """
    parrafos = [p.strip() for p in re.split(r"\n\s*\n", texto) if p.strip()]
    trozos: list[str] = []
    actual = ""
    for parrafo in parrafos:
        piezas = _cortar_largo(parrafo, tamano, solapamiento) if len(parrafo) > tamano else [parrafo]
        for i, pieza in enumerate(piezas):
            if not actual:
                actual = pieza
            elif len(actual) + 2 + len(pieza) <= tamano:
                actual = f"{actual}\n\n{pieza}"
            else:
                trozos.append(actual)
                cola = ""
                # las ventanas de un párrafo largo (i > 0) ya traen su propio solapamiento
                if solapamiento > 0 and i == 0:
                    cola = actual[-solapamiento:]
                    espacio = cola.find(" ")
                    cola = cola[espacio + 1 :] if espacio != -1 else cola
                actual = f"{cola}\n\n{pieza}" if cola else pieza
    if actual:
        trozos.append(actual)
    return trozos


def trocear_markdown(doc: dict, tamano: int = 600, solapamiento: int = 100) -> list[dict]:
    """Trocea un documento Markdown respetando sus secciones (#, ##, ###).

    Cada trozo lleva delante el título del documento y la sección ("encabezado contextual"),
    así el embedding sabe de qué trata aunque el trozo sea corto.
    Devuelve [{"id", "fuente", "seccion", "texto"}].
    """
    titulo_doc = doc["fuente"]
    secciones: list[tuple[str, list[str]]] = []
    ruta_titulos: list[str] = []
    lineas_actuales: list[str] = []

    def _cerrar():
        cuerpo = "\n".join(lineas_actuales).strip()
        if cuerpo:
            secciones.append((" > ".join(ruta_titulos[1:]) or "Introducción", cuerpo))

    for linea in doc["texto"].splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", linea)
        if m:
            _cerrar()
            lineas_actuales = []
            nivel, titulo = len(m.group(1)), m.group(2).strip()
            if nivel == 1:
                titulo_doc = titulo
            ruta_titulos = ruta_titulos[: nivel - 1] + [titulo]
        else:
            lineas_actuales.append(linea)
    _cerrar()

    trozos = []
    for seccion, cuerpo in secciones:
        for n, texto in enumerate(trocear(cuerpo, tamano, solapamiento)):
            trozos.append(
                {
                    "id": f"{doc['fuente']}::{seccion}::{n}",
                    "fuente": doc["fuente"],
                    "seccion": seccion,
                    "texto": f"{titulo_doc} — {seccion}\n{texto}",
                }
            )
    return trozos


def trocear_documentos(docs: list[dict], tamano: int = 600, solapamiento: int = 100) -> list[dict]:
    """Aplica trocear_markdown a una lista de documentos."""
    return [t for d in docs for t in trocear_markdown(d, tamano, solapamiento)]


def tokenizar(texto: str) -> list[str]:
    """Pasa a minúsculas, quita tildes y separa en palabras. 'E-47' se mantiene como 'e-47'.

    Se usa para la búsqueda por palabras clave (BM25) del nivel 5.
    """
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", texto)
