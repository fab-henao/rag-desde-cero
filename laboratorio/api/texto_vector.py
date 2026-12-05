"""Endpoints de la estación DEL TEXTO AL VECTOR (Y DE VUELTA) (#texto-vector) — prefijo /api/texto_vector.

- /convertir : texto → tokens reales de bge-m3 → vector CRUDO del modelo (norma ≈ 26) → vector normalizado (norma 1).
- /guardar   : guarda el texto en lab_experimentos (upsert real, id estable) y da su posición en el mapa 2D.
- /filas     : lo que hay guardado en lab_experimentos.
- /de_vuelta : "del vector al texto": busca con el vector de una fila → el vecino más cercano es su propio texto.
- /comparar  : tokens + vectores de varios textos y el coseno de cada uno con el primero.
"""
from __future__ import annotations

import time
from urllib.parse import quote

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from comun import config
from laboratorio.api.qdrant_vista import (
    COLECCION_EXP,
    existe,
    fila_de_punto,
    rest,
    upsert_texto,
)
from laboratorio.compartido import (
    COLECCION_LAB,
    ErrorLab,
    cliente_ollama,
    con_ollama,
    embed_uno,
    embed_varios,
    proyectar_vector,
    tokenizar_bge,
)

router = APIRouter(prefix="/texto_vector", tags=["texto → vector (estación)"])


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 1)


def _r(x: float, n: int = 6) -> float:
    return round(float(x), n)


def _xy(v) -> list[float] | None:
    """Posición en el mapa 2D de lab_nebula (misma base PCA). None si lab_nebula aún no existe."""
    try:
        return proyectar_vector(np.asarray(v, dtype=np.float64))
    except ErrorLab:
        return None


class PeticionTexto(BaseModel):
    texto: str = Field(..., min_length=1, max_length=4000)


@router.post("/convertir")
def convertir(p: PeticionTexto):
    """Todo el viaje de un texto: tokens, vector crudo de bge-m3, normalización y comprobación con /api/embed."""
    texto = p.texto
    if not texto.strip():
        raise ErrorLab("Escribe algún texto para convertirlo.", "", "", 400)
    t = time.perf_counter()
    tokens, aviso = tokenizar_bge(texto)
    ms_tok = _ms(t)

    # Vector crudo: el endpoint clásico de Ollama (/api/embeddings) devuelve la salida SIN normalizar.
    t = time.perf_counter()
    with con_ollama():
        crudo = np.asarray(cliente_ollama().embeddings(model=config.MODELO_EMBEDDINGS, prompt=texto).embedding,
                           dtype=np.float64)
    ms_modelo = _ms(t)
    if crudo.size == 0:
        raise ErrorLab("Ollama devolvió un vector vacío.", "Prueba con otro texto o reinicia Ollama.", "ollama", 502)
    norma_cruda = float(np.linalg.norm(crudo))
    normal = crudo / (norma_cruda or 1.0)

    # El que usa todo el curso (/api/embed de Ollama, comun.embed) ya viene normalizado: lo comprobamos.
    t = time.perf_counter()
    oficial = np.asarray(embed_uno(texto), dtype=np.float64)
    ms_oficial = _ms(t)
    coseno = float(normal @ oficial / (np.linalg.norm(oficial) or 1.0))

    return {
        "texto": texto,
        "caracteres": len(texto),
        "bytes_utf8": len(texto.encode("utf-8")),
        "tokens": tokens,
        "n_tokens": len(tokens),
        "aviso": aviso,
        "respaldo": aviso is not None,
        "vector_crudo": [_r(x) for x in crudo],
        "norma_cruda": _r(norma_cruda),
        "vector": [_r(x) for x in normal],
        "norma": _r(np.linalg.norm(normal)),
        "min": _r(normal.min()),
        "max": _r(normal.max()),
        "media": _r(normal.mean(), 7),
        "dimensiones": int(normal.size),
        "coseno_con_embed": _r(coseno, 6),
        "coincide_con_embed": coseno > 0.9999,
        "norma_embed": _r(np.linalg.norm(oficial)),
        "ms_tokenizar": ms_tok,
        "ms_modelo": ms_modelo,
        "ms_embed": ms_oficial,
        "modelo": config.MODELO_EMBEDDINGS,
    }


@router.post("/guardar")
def guardar(p: PeticionTexto):
    """Guarda el texto (vector + payload) en lab_experimentos con un upsert real a Qdrant."""
    r = upsert_texto(p.texto, "texto-vector", "texto-vector")
    r["xy"] = _xy(r["vector"])
    return r


@router.get("/filas")
def filas():
    """Todas las filas de lab_experimentos (sin el vector completo) con su posición en el mapa 2D."""
    hay, _ = existe(COLECCION_EXP)
    if not hay:
        return {"coleccion": COLECCION_EXP, "existe": False, "filas": [], "n": 0}
    puntos, offset = [], None
    while True:
        cuerpo: dict = {"limit": 256, "with_payload": True, "with_vector": True}
        if offset is not None:
            cuerpo["offset"] = offset
        datos, _ = rest("POST", f"/collections/{COLECCION_EXP}/points/scroll", cuerpo)
        res = datos.get("result") or {}
        puntos.extend(res.get("points", []))
        offset = res.get("next_page_offset")
        if offset is None:
            break
    salida = []
    for pt in puntos:
        fila = fila_de_punto(pt)
        fila["xy"] = _xy(pt.get("vector") or [])
        fila["vista"] = [_r(x, 4) for x in (pt.get("vector") or [])[:3]]
        salida.append(fila)
    salida.sort(key=lambda f: f.get("creado") or "", reverse=True)
    return {"coleccion": COLECCION_EXP, "existe": True, "filas": salida, "n": len(salida)}


class PeticionDeVuelta(BaseModel):
    id: str = Field(..., min_length=1, max_length=80)
    k: int = Field(5, ge=1, le=20)


@router.post("/de_vuelta")
def de_vuelta(p: PeticionDeVuelta):
    """Del vector "al texto": se busca con el vector guardado y se lee el payload del vecino más cercano."""
    if not existe(COLECCION_EXP)[0]:
        raise ErrorLab(f"Todavía no existe la colección {COLECCION_EXP} (o la vaciaste).",
                       "Guarda primero un texto: paso 6 «Guardar» del panel 01.", "qdrant", 404)
    datos, reg_get = rest("GET", f"/collections/{COLECCION_EXP}/points/{quote(p.id, safe='')}")
    pt = datos.get("result") or {}
    vector = pt.get("vector") or []
    if isinstance(vector, dict):
        vector = next(iter(vector.values()), [])
    if not vector:
        raise ErrorLab("Ese punto no tiene vector.", "Elige otra fila.", "qdrant", 404)
    cuerpo = {"query": vector, "limit": p.k, "with_payload": True}
    res, reg_q = rest("POST", f"/collections/{COLECCION_EXP}/points/query", cuerpo)
    vecinos = [{"id": str(x["id"]), "score": _r(x["score"]), "texto": (x.get("payload") or {}).get("texto", ""),
                "fuente": (x.get("payload") or {}).get("fuente", ""), "es_el_mismo": str(x["id"]) == str(pt.get("id"))}
               for x in (res.get("result") or {}).get("points", [])]
    vecinos_nebula = []
    reg_n = None
    hay_nebula, _ = existe(COLECCION_LAB)
    if hay_nebula:
        res_n, reg_n = rest("POST", f"/collections/{COLECCION_LAB}/points/query",
                            {"query": vector, "limit": 3, "with_payload": True})
        vecinos_nebula = [{"id": str(x["id"]), "score": _r(x["score"]),
                           "texto": (x.get("payload") or {}).get("texto", ""),
                           "fuente": (x.get("payload") or {}).get("fuente", ""),
                           "seccion": (x.get("payload") or {}).get("seccion", "")}
                          for x in (res_n.get("result") or {}).get("points", [])]
    return {
        "punto": {"id": str(pt.get("id")), "payload": pt.get("payload") or {}, "vector": [_r(x) for x in vector]},
        "vecinos": vecinos,
        "vecinos_nebula": vecinos_nebula,
        "registros": [reg_get, reg_q] + ([reg_n] if reg_n else []),
    }


class PeticionComparar(BaseModel):
    textos: list[str] = Field(..., min_length=1, max_length=8)


@router.post("/comparar")
def comparar(p: PeticionComparar):
    """Tokens y vector de cada texto, y el coseno de cada uno con el PRIMERO (la base)."""
    textos = [t for t in p.textos]
    if any(not t.strip() for t in textos):
        raise ErrorLab("Hay un texto vacío en la comparación.", "Escribe algo en cada casilla.", "", 400)
    t = time.perf_counter()
    m = np.asarray(embed_varios(textos), dtype=np.float64)
    ms = _ms(t)
    normas = np.linalg.norm(m, axis=1)
    mn = m / np.where(normas == 0, 1, normas)[:, None]
    matriz = mn @ mn.T
    items = []
    aviso = None
    for i, texto in enumerate(textos):
        tokens, av = tokenizar_bge(texto)
        aviso = aviso or av
        items.append({
            "texto": texto,
            "tokens": tokens,
            "n_tokens": len(tokens),
            "vector": [_r(x) for x in m[i]],
            "norma": _r(normas[i]),
            "coseno_con_base": _r(matriz[0, i]),
            "distancia_con_base": _r(np.linalg.norm(mn[i] - mn[0])),
        })
    return {"items": items, "matriz": [[_r(x, 4) for x in fila] for fila in matriz], "ms": ms, "aviso": aviso,
            "dimensiones": int(m.shape[1]), "modelo": config.MODELO_EMBEDDINGS}
