"""Ejercicio 3.4 · Buscador semántico de la FAQ (Ollama + Qdrant)

¡Ahora con IA de verdad! Vas a construir el buscador que la app de Nébula Café podría usar para
responder a sus clientes: guardas las preguntas frecuentes en Qdrant con embeddings de `bge-m3`
y buscas por significado.

Necesitas Ollama (con bge-m3) y Qdrant encendidos.

La función `cargar_faq()` ya está hecha: devuelve una ficha por pregunta, así:

    {"id": 1, "pregunta": "¿Hay wifi?", "respuesta": "Sí, el wifi es gratuito...",
     "texto": "¿Hay wifi?\\nSí, el wifi es gratuito..."}

Completa:

1. `indexar_faq(coleccion=COLECCION_FAQ) -> int`
   - Calcula los embeddings del campo "texto" de cada ficha con `embed` (de `comun`).
   - (Re)crea la colección con el tamaño de esos vectores y métrica COSENO.
   - Inserta un punto por ficha: id = ficha["id"], payload con "pregunta", "respuesta" y "texto".
   - Devuelve cuántas fichas indexó.

2. `buscar_faq(consulta, k=1, coleccion=COLECCION_FAQ) -> list[dict]`
   - Calcula el embedding de la consulta y busca en Qdrant los k puntos más parecidos.
   - Devuelve una lista de diccionarios: el payload + "score", de mayor a menor score.

Ejemplo (después de indexar):

    >>> buscar_faq("¿Puedo llevar a mi perro?")[0]["pregunta"]
    '¿Puedo ir con mi mascota?'

No uses `comun.base_vectorial.indexar` ni `buscar`: el objetivo es que lo hagas tú con `qdrant_client`.

Corrige con:  uv run curso ejercicio 3.4
"""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: F401

from comun import embed  # noqa: F401
from comun.config import DIR_DOCUMENTOS, QDRANT_URL

COLECCION_FAQ = "n3_ejercicio_faq"


def cargar_faq() -> list[dict]:
    """(YA HECHA) Una ficha por cada sección '## pregunta' de preguntas_frecuentes.md."""
    texto = (DIR_DOCUMENTOS / "preguntas_frecuentes.md").read_text(encoding="utf-8")
    fichas = []
    for i, bloque in enumerate(texto.split("\n## ")[1:]):
        pregunta, _, respuesta = bloque.partition("\n")
        pregunta, respuesta = pregunta.strip(), respuesta.strip()
        fichas.append({"id": i, "pregunta": pregunta, "respuesta": respuesta, "texto": f"{pregunta}\n{respuesta}"})
    return fichas


def cliente_qdrant() -> QdrantClient:
    """(YA HECHA) Cliente conectado al Qdrant del curso."""
    return QdrantClient(url=QDRANT_URL)


def indexar_faq(coleccion: str = COLECCION_FAQ) -> int:
    """Guarda las fichas de la FAQ en Qdrant con sus embeddings. Devuelve cuántas guardó."""
    raise NotImplementedError("TODO: embed de los textos, recrear la colección y upsert de los puntos")


def buscar_faq(consulta: str, k: int = 1, coleccion: str = COLECCION_FAQ) -> list[dict]:
    """Las k fichas más parecidas a la consulta: [{"pregunta", "respuesta", "texto", "score"}, ...]."""
    raise NotImplementedError("TODO: embed de la consulta y cliente.query_points(...)")
