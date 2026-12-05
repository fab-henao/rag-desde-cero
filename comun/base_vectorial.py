"""Guardar y buscar trozos en Qdrant (la base de datos vectorial). Lo construyes en los niveles 3 y 5."""
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from .config import COLECCION, QDRANT_URL
from .llm import embed
from .texto import tokenizar


def cliente_qdrant() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def _id_estable(trozo: dict) -> str:
    """Mismo trozo -> mismo id. Así re-indexar un documento lo actualiza en vez de duplicarlo."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, trozo.get("id") or trozo["texto"]))


def crear_coleccion(coleccion: str = COLECCION, dimensiones: int | None = None, recrear: bool = False):
    qc = cliente_qdrant()
    if recrear and qc.collection_exists(coleccion):
        qc.delete_collection(coleccion)
    if not qc.collection_exists(coleccion):
        dimensiones = dimensiones or embed("hola").shape[1]
        qc.create_collection(
            collection_name=coleccion,
            vectors_config=VectorParams(size=dimensiones, distance=Distance.COSINE),
        )
    return qc


def indexar(trozos: list[dict], coleccion: str = COLECCION, recrear: bool = False, lote: int = 32) -> int:
    """Calcula el embedding de cada trozo y lo guarda en Qdrant junto con sus datos (payload)."""
    qc = crear_coleccion(coleccion, recrear=recrear)
    for i in range(0, len(trozos), lote):
        grupo = trozos[i : i + lote]
        vectores = embed([t["texto"] for t in grupo])
        qc.upsert(
            collection_name=coleccion,
            points=[
                PointStruct(id=_id_estable(t), vector=v.tolist(), payload=t)
                for t, v in zip(grupo, vectores)
            ],
        )
    _cache_bm25.pop(coleccion, None)
    return len(trozos)


def buscar(pregunta: str, k: int = 4, coleccion: str = COLECCION, fuente: str | None = None) -> list[dict]:
    """Búsqueda semántica. Devuelve los k trozos más parecidos con su 'score' (similitud coseno)."""
    filtro = None
    if fuente:
        filtro = Filter(must=[FieldCondition(key="fuente", match=MatchValue(value=fuente))])
    resultado = cliente_qdrant().query_points(
        collection_name=coleccion,
        query=embed(pregunta)[0].tolist(),
        limit=k,
        query_filter=filtro,
        with_payload=True,
    )
    return [{**p.payload, "score": p.score} for p in resultado.points]


def todos_los_trozos(coleccion: str = COLECCION) -> list[dict]:
    """Recorre la colección completa (sin vectores). Útil para BM25 y para inspeccionar."""
    qc = cliente_qdrant()
    trozos, offset = [], None
    while True:
        puntos, offset = qc.scroll(coleccion, limit=256, offset=offset, with_payload=True, with_vectors=False)
        trozos.extend(p.payload for p in puntos)
        if offset is None:
            return trozos


_cache_bm25: dict[str, tuple] = {}


def buscar_bm25(pregunta: str, k: int = 4, coleccion: str = COLECCION) -> list[dict]:
    """Búsqueda por palabras clave (BM25). Buena para códigos, nombres propios y números exactos."""
    from rank_bm25 import BM25Okapi

    if coleccion not in _cache_bm25:
        trozos = todos_los_trozos(coleccion)
        _cache_bm25[coleccion] = (trozos, BM25Okapi([tokenizar(t["texto"]) for t in trozos]))
    trozos, bm25 = _cache_bm25[coleccion]
    puntajes = bm25.get_scores(tokenizar(pregunta))
    orden = sorted(range(len(trozos)), key=lambda i: -puntajes[i])[:k]
    return [{**trozos[i], "score": float(puntajes[i])} for i in orden]


def fusion_rrf(listas: list[list[dict]], k: int = 4, constante: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion: combina rankings sumando 1/(constante + posición)."""
    puntos: dict[str, float] = {}
    por_id: dict[str, dict] = {}
    for lista in listas:
        for posicion, trozo in enumerate(lista, start=1):
            clave = trozo.get("id") or trozo["texto"]
            puntos[clave] = puntos.get(clave, 0.0) + 1.0 / (constante + posicion)
            por_id.setdefault(clave, trozo)
    mejores = sorted(puntos, key=lambda c: -puntos[c])[:k]
    return [{**por_id[c], "score": puntos[c]} for c in mejores]


def buscar_hibrido(pregunta: str, k: int = 4, coleccion: str = COLECCION, candidatos: int = 20) -> list[dict]:
    """Búsqueda híbrida = semántica + palabras clave, fusionadas con RRF."""
    return fusion_rrf(
        [buscar(pregunta, candidatos, coleccion), buscar_bm25(pregunta, candidatos, coleccion)], k=k
    )
