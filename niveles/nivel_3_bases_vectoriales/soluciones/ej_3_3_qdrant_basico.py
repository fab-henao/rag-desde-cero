"""Solución de referencia · Ejercicio 3.3 · Qdrant con vectores inventados"""
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)


def crear_coleccion(cliente: QdrantClient, nombre: str, dimensiones: int = 4) -> None:
    if cliente.collection_exists(nombre):
        cliente.delete_collection(nombre)
    cliente.create_collection(
        collection_name=nombre,
        vectors_config=VectorParams(size=dimensiones, distance=Distance.COSINE),
    )


def insertar_productos(cliente: QdrantClient, nombre: str, productos: list[dict]) -> int:
    puntos = [
        PointStruct(
            id=p["id"],
            vector=list(p["vector"]),
            payload={c: v for c, v in p.items() if c not in ("id", "vector")},
        )
        for p in productos
    ]
    cliente.upsert(collection_name=nombre, points=puntos)
    return len(puntos)


def buscar_productos(
    cliente: QdrantClient,
    nombre: str,
    vector: list[float],
    k: int = 3,
    categoria: str | None = None,
    precio_max: float | None = None,
) -> list[dict]:
    condiciones = []
    if categoria is not None:
        condiciones.append(FieldCondition(key="categoria", match=MatchValue(value=categoria)))
    if precio_max is not None:
        condiciones.append(FieldCondition(key="precio", range=Range(lte=precio_max)))
    puntos = cliente.query_points(
        collection_name=nombre,
        query=list(vector),
        limit=k,
        query_filter=Filter(must=condiciones) if condiciones else None,
        with_payload=True,
    ).points
    return [{**p.payload, "id": p.id, "score": p.score} for p in puntos]
