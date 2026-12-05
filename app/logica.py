"""Lógica de la app "Chat con tus documentos" (sin Streamlit).

Separamos la lógica de la interfaz por dos motivos:
  1. Se puede probar con `uv run python` sin abrir el navegador.
  2. Si mañana cambias Streamlit por otra interfaz (una API, un bot), esto se reutiliza tal cual.

Piezas:
  - Conversación: reformular preguntas de seguimiento en preguntas autónomas.
  - Ingesta incremental: hash del contenido + ids estables para no duplicar ni re-indexar de más.
  - Consulta: recuperar (semántica o híbrida) y responder en streaming.

Prueba rápida:  uv run python app/logica.py
"""
from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Iterator
from pathlib import Path

from comun import (
    COLECCION,
    DIR_DOCUMENTOS,
    MODELO_LLM,
    cargar_documentos,
    chat,
    leer_pdf,
    modelos_instalados,
    trocear_markdown,
)

EXTENSIONES_PERMITIDAS = {".md", ".txt", ".pdf"}

# ------------------------------------------------------------------ conversación

SISTEMA_REFORMULAR = """Reescribes preguntas de seguimiento para que se entiendan solas, sin leer la conversación.
Agrega a la pregunta el tema concreto del que se viene hablando en el historial (producto, código, lugar, persona).
Si la pregunta trata de un tema nuevo que no aparece en el historial, devuélvela igual.
NO respondas la pregunta. Devuelve SOLO la pregunta reescrita, en una línea, en español.

Ejemplo:
HISTORIAL:
Usuario: ¿A qué hora abre la biblioteca central?
Asistente: Abre a las 9:00.
PREGUNTA DE SEGUIMIENTO: ¿y los sábados?
PREGUNTA AUTÓNOMA: ¿A qué hora abre la biblioteca central los sábados?"""


def mensajes_reformulacion(
    historial: list[dict], pregunta: str, max_turnos: int = 3, max_caracteres: int = 400
) -> list[dict]:
    """Construye los mensajes para pedirle al LLM una pregunta autónoma.

    historial: [{"role": "user"|"assistant", "content": "..."}] (lo más antiguo primero).
    Solo usa los últimos `max_turnos` turnos (pregunta + respuesta = 1 turno) para no gastar contexto.
    Si no hay historial devuelve [] (no hace falta llamar al LLM).
    """
    if not historial:
        return []
    recientes = historial[-2 * max_turnos :]
    lineas = []
    for m in recientes:
        quien = "Usuario" if m["role"] == "user" else "Asistente"
        texto = " ".join(str(m["content"]).split())
        if len(texto) > max_caracteres:
            texto = texto[:max_caracteres] + "…"
        lineas.append(f"{quien}: {texto}")
    contenido = (
        "HISTORIAL:\n" + "\n".join(lineas) + f"\n\nPREGUNTA DE SEGUIMIENTO: {pregunta}\n\nPREGUNTA AUTÓNOMA:"
    )
    return [{"role": "system", "content": SISTEMA_REFORMULAR}, {"role": "user", "content": contenido}]


def limpiar_reformulacion(texto: str, original: str) -> str:
    """Los modelos pequeños a veces añaden comillas, prefijos o varias líneas. Nos quedamos con lo útil."""
    for linea in texto.strip().splitlines():
        linea = linea.strip().strip('"“”«»*').strip()
        for prefijo in ("PREGUNTA AUTÓNOMA:", "Pregunta autónoma:", "Pregunta:"):
            if linea.startswith(prefijo):
                linea = linea[len(prefijo) :].strip()
        if linea:
            return linea
    return original


def reformular(historial: list[dict], pregunta: str, modelo: str | None = None) -> str:
    """Devuelve una versión autónoma de la pregunta (o la misma si no hay historial)."""
    mensajes = mensajes_reformulacion(historial, pregunta)
    if not mensajes:
        return pregunta
    texto = chat(mensajes, modelo=modelo, temperatura=0.0)
    return limpiar_reformulacion(texto, pregunta)


# ------------------------------------------------------------------ ingesta incremental


def hash_texto(texto: str) -> str:
    """Huella del contenido: si cambia una sola letra, cambia el hash."""
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def pdf_a_markdown(nombre: str, paginas: list[dict]) -> str:
    """Convierte las páginas de un PDF en un Markdown con una sección por página.

    Así todos los formatos pasan por el mismo troceador (trocear_markdown).
    """
    partes = [f"# {nombre}", ""]
    for p in paginas:
        partes += [f"## {p['seccion'].capitalize()}", "", p["texto"], ""]
    return "\n".join(partes)


def leer_archivo_subido(nombre: str, contenido: bytes) -> dict:
    """Convierte un archivo subido (md/txt/pdf) en un documento {"fuente", "texto"}."""
    extension = Path(nombre).suffix.lower()
    if extension not in EXTENSIONES_PERMITIDAS:
        raise ValueError(f"Formato no soportado: {extension}. Usa .md, .txt o .pdf")
    if extension == ".pdf":
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / nombre
            ruta.write_bytes(contenido)
            paginas = leer_pdf(ruta)
        if not paginas:
            raise ValueError(f"No pude extraer texto de {nombre} (¿es un PDF escaneado?).")
        return {"fuente": nombre, "texto": pdf_a_markdown(nombre, paginas)}
    return {"fuente": nombre, "texto": contenido.decode("utf-8", errors="replace")}


def clasificar_documentos(hashes_guardados: dict[str, str], documentos: list[dict]) -> dict[str, list[dict]]:
    """Separa los documentos en nuevos, cambiados y sin cambios comparando hashes.

    Devuelve {"nuevos": [...], "cambiados": [...], "sin_cambios": [...]} y añade "hash" a cada documento.
    """
    grupos: dict[str, list[dict]] = {"nuevos": [], "cambiados": [], "sin_cambios": []}
    for doc in documentos:
        doc = {**doc, "hash": hash_texto(doc["texto"])}
        guardado = hashes_guardados.get(doc["fuente"])
        if guardado is None:
            grupos["nuevos"].append(doc)
        elif guardado != doc["hash"]:
            grupos["cambiados"].append(doc)
        else:
            grupos["sin_cambios"].append(doc)
    return grupos


def trocear_para_indexar(documentos: list[dict], tamano: int = 600, solapamiento: int = 100) -> list[dict]:
    """Trocea y guarda en cada trozo el hash de su documento (para la próxima ingesta)."""
    trozos = []
    for doc in documentos:
        for t in trocear_markdown(doc, tamano, solapamiento):
            t["hash_doc"] = doc.get("hash") or hash_texto(doc["texto"])
            trozos.append(t)
    return trozos


def hashes_en_coleccion(coleccion: str = COLECCION) -> dict[str, str]:
    """Lee de Qdrant qué documentos hay y con qué hash se indexaron. {fuente: hash}."""
    from comun import cliente_qdrant, todos_los_trozos

    if not cliente_qdrant().collection_exists(coleccion):
        return {}
    return {t["fuente"]: t.get("hash_doc", "") for t in todos_los_trozos(coleccion)}


def borrar_documento(fuente: str, coleccion: str = COLECCION) -> None:
    """Borra de Qdrant todos los trozos de un documento (antes de re-indexar su versión nueva)."""
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

    from comun import base_vectorial, cliente_qdrant

    cliente_qdrant().delete(
        collection_name=coleccion,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="fuente", match=MatchValue(value=fuente))])
        ),
    )
    base_vectorial._cache_bm25.pop(coleccion, None)  # el índice BM25 en memoria quedó viejo


def ingestar(documentos: list[dict], coleccion: str = COLECCION) -> dict:
    """Ingesta incremental: solo trocea y calcula embeddings de lo nuevo o cambiado.

    Devuelve un resumen {"nuevos": [fuentes], "cambiados": [...], "sin_cambios": [...], "trozos": n}.
    """
    from comun import indexar

    grupos = clasificar_documentos(hashes_en_coleccion(coleccion), documentos)
    for doc in grupos["cambiados"]:
        borrar_documento(doc["fuente"], coleccion)  # si el doc ahora tiene menos trozos, no quedan restos
    trozos = trocear_para_indexar(grupos["nuevos"] + grupos["cambiados"])
    if trozos:
        indexar(trozos, coleccion)
    resumen = {nombre: [d["fuente"] for d in docs] for nombre, docs in grupos.items()}
    resumen["trozos"] = len(trozos)
    return resumen


def ingestar_carpeta(carpeta: Path | str = DIR_DOCUMENTOS, coleccion: str = COLECCION) -> dict:
    """Ingesta incremental de todos los .md/.txt de una carpeta (por defecto datos/documentos)."""
    return ingestar(cargar_documentos(carpeta), coleccion)


def contar_trozos(coleccion: str = COLECCION) -> int:
    from comun import cliente_qdrant

    qc = cliente_qdrant()
    if not qc.collection_exists(coleccion):
        return 0
    return qc.count(coleccion).count


# ------------------------------------------------------------------ consulta

# Igual que comun.SISTEMA_RAG, pero sin mencionar a Nébula Café: la app sirve para CUALQUIER documento.
# Personalízalo para tu proyecto (por ejemplo: "Eres el asistente del club de ciclismo ...").
SISTEMA_APP = """Eres un asistente que responde preguntas sobre los documentos del usuario.
Responde SOLO con la información del CONTEXTO que te entregan.
Si la respuesta no está en el contexto, responde exactamente: "No lo encuentro en los documentos."
Cita las fuentes con su número entre corchetes, por ejemplo [1] o [2][3].
Responde en español, en pocas frases."""


def recuperar(pregunta: str, k: int = 4, hibrida: bool = False, coleccion: str = COLECCION) -> list[dict]:
    """Busca los k trozos más útiles. Semántica (coseno) o híbrida (semántica + BM25 con RRF)."""
    from comun import buscar, buscar_hibrido

    if contar_trozos(coleccion) == 0:  # colección inexistente o vacía (p. ej. un nombre nuevo en la barra lateral)
        return []
    if hibrida:
        return buscar_hibrido(pregunta, k=k, coleccion=coleccion)
    return buscar(pregunta, k=k, coleccion=coleccion)


def responder_stream(pregunta: str, trozos: list[dict], modelo: str | None = None) -> Iterator[str]:
    """Genera la respuesta a trozos (streaming) usando el prompt RAG de comun."""
    from comun import responder

    if not trozos:
        return iter(["No hay documentos indexados todavía. Usa el botón **Indexar** de la barra lateral."])
    return responder(pregunta, trozos, stream=True, sistema=SISTEMA_APP, modelo=modelo, temperatura=0.1)


def describir_fuente(trozo: dict, posicion: int, hibrida: bool = False) -> str:
    """Una línea legible para mostrar una fuente con su score."""
    tipo = "RRF" if hibrida else "coseno"
    return f"[{posicion}] {trozo['fuente']} › {trozo.get('seccion', '')} — score {tipo}: {trozo['score']:.3f}"


def vista_previa(trozo: dict, largo: int = 280) -> str:
    """Texto del trozo sin la primera línea (el encabezado contextual), recortado."""
    lineas = trozo["texto"].split("\n", 1)
    cuerpo = lineas[1] if len(lineas) > 1 else lineas[0]
    cuerpo = " ".join(cuerpo.split())
    return cuerpo if len(cuerpo) <= largo else cuerpo[:largo] + "…"


def historial_para_llm(historial: list[dict]) -> list[dict]:
    """Quita los campos extra (fuentes, pregunta autónoma) y deja solo role/content."""
    return [{"role": m["role"], "content": m["content"]} for m in historial]


def estado_servicios() -> dict:
    """Comprueba Ollama, Qdrant y los modelos. Nunca lanza excepciones."""
    estado = {"ollama": False, "qdrant": False, "modelos": [], "modelo_llm_ok": False}
    try:
        estado["modelos"] = modelos_instalados()
        estado["ollama"] = True
        nombres = set(estado["modelos"]) | {m.removesuffix(":latest") for m in estado["modelos"]}
        estado["modelo_llm_ok"] = MODELO_LLM in nombres or f"{MODELO_LLM}:latest" in nombres
    except Exception:
        pass
    try:
        from comun import cliente_qdrant

        cliente_qdrant().get_collections()
        estado["qdrant"] = True
    except Exception:
        pass
    return estado


if __name__ == "__main__":
    # Prueba sin Streamlit de las funciones puras (no necesita servicios).
    historial = [
        {"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
        {"role": "assistant", "content": "El Café Aurora cuesta $3.900 [1]."},
    ]
    print(mensajes_reformulacion(historial, "¿Y qué lleva?")[1]["content"])
    print(clasificar_documentos({"a.md": hash_texto("hola")}, [{"fuente": "a.md", "texto": "hola"},
                                                                 {"fuente": "b.md", "texto": "nuevo"}]).keys())
    print(limpiar_reformulacion('"¿Qué ingredientes lleva el Café Aurora?"', "x"))
    print("Servicios:", estado_servicios())
