"""Ejercicio 3.3 · Qdrant con vectores inventados

Vas a practicar las operaciones básicas de Qdrant SIN embeddings reales: cada bebida de
Nébula Café tendrá un vector inventado de 4 dimensiones:

    [intensidad, leche, dulzor, frío]

Así puedes razonar los resultados a mano. (Necesitas Qdrant encendido: `docker compose up -d`.)

Cada producto llega como un diccionario:

    {"id": 4, "vector": [0.5, 0.7, 0.6, 0.0], "nombre": "Café Aurora", "categoria": "autor", "precio": 3900}

Completa tres funciones:

1. `crear_coleccion(cliente, nombre, dimensiones=4)`
   Crea la colección con vectores de `dimensiones` y métrica COSENO. Si ya existe, bórrala
   antes (queremos empezar siempre de cero).

2. `insertar_productos(cliente, nombre, productos) -> int`
   Inserta cada producto como un punto: id = producto["id"], vector = producto["vector"] y
   payload = todas las demás claves (nombre, categoria, precio...). Devuelve cuántos insertó.

3. `buscar_productos(cliente, nombre, vector, k=3, categoria=None, precio_max=None) -> list[dict]`
   Busca los k puntos más parecidos a `vector`. Si `categoria` no es None, solo de esa
   categoría; si `precio_max` no es None, solo los de precio <= precio_max (pueden venir los dos).
   Devuelve una lista de diccionarios: el payload + "id" + "score", de mayor a menor score:

       [{"id": 7, "score": 0.95, "nombre": "Agujero Negro", "categoria": "autor", "precio": 3200}, ...]

   El filtro debe aplicarlo Qdrant (con `query_filter`), no tú después en Python.

Corrige con:  uv run curso ejercicio 3.3
"""
from qdrant_client import QdrantClient
from qdrant_client.models import (  # noqa: F401  (te dejamos importado lo que vas a necesitar)
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)


def crear_coleccion(cliente: QdrantClient, nombre: str, dimensiones: int = 4) -> None:
    """Crea (o recrea desde cero) una colección con métrica coseno."""
    raise NotImplementedError("TODO: borra la colección si existe y créala con VectorParams(size=..., distance=...)")


def insertar_productos(cliente: QdrantClient, nombre: str, productos: list[dict]) -> int:
    """Inserta los productos como puntos (id + vector + payload). Devuelve cuántos insertó."""
    raise NotImplementedError("TODO: convierte cada producto en PointStruct y usa cliente.upsert")


def buscar_productos(
    cliente: QdrantClient,
    nombre: str,
    vector: list[float],
    k: int = 3,
    categoria: str | None = None,
    precio_max: float | None = None,
) -> list[dict]:
    """Top-k por similitud, con filtros opcionales por categoría y precio máximo."""
    raise NotImplementedError("TODO: arma el Filter (si hace falta) y llama a cliente.query_points")
