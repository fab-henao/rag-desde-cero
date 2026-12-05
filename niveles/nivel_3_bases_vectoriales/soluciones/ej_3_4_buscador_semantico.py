"""Solución de referencia · Ejercicio 3.4 · Buscador semántico de la FAQ"""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from comun import embed
from comun.config import DIR_DOCUMENTOS, QDRANT_URL

COLECCION_FAQ = "n3_ejercicio_faq"


def cargar_faq() -> list[dict]:
    texto = (DIR_DOCUMENTOS / "preguntas_frecuentes.md").read_text(encoding="utf-8")
    fichas = []
    for i, bloque in enumerate(texto.split("\n## ")[1:]):
        pregunta, _, respuesta = bloque.partition("\n")
        pregunta, respuesta = pregunta.strip(), respuesta.strip()
        fichas.append({"id": i, "pregunta": pregunta, "respuesta": respuesta, "texto": f"{pregunta}\n{respuesta}"})
    return fichas


def cliente_qdrant() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def indexar_faq(coleccion: str = COLECCION_FAQ) -> int:
    fichas = cargar_faq()
    vectores = embed([f["texto"] for f in fichas])
    cliente = cliente_qdrant()
    if cliente.collection_exists(coleccion):
        cliente.delete_collection(coleccion)
    cliente.create_collection(
        collection_name=coleccion,
        vectors_config=VectorParams(size=vectores.shape[1], distance=Distance.COSINE),
    )
    cliente.upsert(
        collection_name=coleccion,
        points=[
            PointStruct(
                id=f["id"],
                vector=v.tolist(),
                payload={"pregunta": f["pregunta"], "respuesta": f["respuesta"], "texto": f["texto"]},
            )
            for f, v in zip(fichas, vectores)
        ],
    )
    return len(fichas)


def buscar_faq(consulta: str, k: int = 1, coleccion: str = COLECCION_FAQ) -> list[dict]:
    puntos = cliente_qdrant().query_points(
        collection_name=coleccion,
        query=embed(consulta)[0].tolist(),
        limit=k,
        with_payload=True,
    ).points
    return [{**p.payload, "score": p.score} for p in puntos]
