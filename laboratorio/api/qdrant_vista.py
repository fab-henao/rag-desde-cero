"""Endpoints de la estación DENTRO DE QDRANT (#qdrant) — prefijo /api/qdrant_vista.

Todo lo que hace esta estación contra Qdrant pasa por su API REST de verdad (httpx), y cada respuesta
incluye `registros`: la petición exacta (método, URL, cuerpo JSON) y la respuesta de Qdrant, con los
vectores recortados para que se puedan leer. Así el alumno ve "lo que viaja por el cable".

Reglas de colecciones (CONTRATO.md §5):
- lab_nebula        → solo lectura (la usan todas las estaciones).
- lab_experimentos  → la caja de arena del alumno: aquí se inserta y se borra (también la usa #texto-vector).

Las utilidades `rest`, `asegurar_experimentos`, `upsert_texto`, `contar`, ... también las importa
laboratorio/api/texto_vector.py.
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime
from typing import Any
from urllib.parse import quote, urlencode

import httpx
import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from comun import config
from laboratorio.compartido import (
    ARREGLO_QDRANT,
    COLECCION_LAB,
    ErrorLab,
    embed_uno,
    nombre_coleccion_lab,
    url_rapida,
)

router = APIRouter(prefix="/qdrant_vista", tags=["qdrant (estación)"])

COLECCION_EXP = nombre_coleccion_lab("experimentos")  # → "lab_experimentos"
COLECCIONES_VISIBLES = (COLECCION_LAB, COLECCION_EXP)
URL_MOSTRAR = config.QDRANT_URL.rstrip("/")
DIMENSIONES = 1024
MINI = 128  # nº de dimensiones que se envían para el mini-código de barras de la tabla

_http = httpx.Client(base_url=url_rapida(config.QDRANT_URL), timeout=20)


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 1)


def _r(x: float, n: int = 6) -> float:
    return round(float(x), n)


# ----------------------------------------------------------------------------------------------
# REST con registro (petición → respuesta) para enseñar
# ----------------------------------------------------------------------------------------------
def recortar(x: Any, mostrar: int = 4) -> Any:
    """Copia de x apta para mostrar: las listas largas de números se cortan ("… 1020 números más")."""
    if isinstance(x, dict):
        return {k: recortar(v, mostrar) for k, v in x.items()}
    if isinstance(x, list):
        if len(x) > 8 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x):
            return [round(float(v), 4) for v in x[:mostrar]] + [f"… {len(x) - mostrar} números más"]
        return [recortar(v, mostrar) for v in x]
    if isinstance(x, str) and len(x) > 400:
        return x[:400] + f"… ({len(x) - 400} caracteres más)"
    return x


def rest(metodo: str, ruta: str, cuerpo: dict | None = None, params: dict | None = None,
         permitir: tuple[int, ...] = ()) -> tuple[dict, dict]:
    """Llama a la API REST de Qdrant. Devuelve (json_respuesta, registro_para_mostrar).

    Lanza ErrorLab (503 si Qdrant no responde; 409 si la colección no existe; 502 en otros errores),
    salvo para los códigos incluidos en `permitir`.
    """
    t = time.perf_counter()
    try:
        r = _http.request(metodo, ruta, json=cuerpo, params=params)
    except httpx.HTTPError as exc:
        raise ErrorLab(
            f"No puedo hablar con Qdrant en {config.QDRANT_URL}. ¿Está encendido Docker?", ARREGLO_QDRANT, "qdrant"
        ) from exc
    ms = _ms(t)
    try:
        datos = r.json()
    except ValueError:
        datos = {"texto": r.text[:500]}
    url = URL_MOSTRAR + ruta + (f"?{urlencode(params)}" if params else "")
    registro = {
        "metodo": metodo,
        "url": url,
        "cuerpo": recortar(cuerpo) if cuerpo is not None else None,
        "estado": r.status_code,
        "ms": ms,
        "respuesta": recortar(datos),
    }
    if r.status_code >= 400 and r.status_code not in permitir:
        error = (datos.get("status") or {}).get("error") if isinstance(datos, dict) and isinstance(datos.get("status"), dict) else None
        error = error or str(datos)[:300]
        if r.status_code == 404 and "point" in error.lower():
            raise ErrorLab(
                f"Ese punto ya no existe en Qdrant: {error}",
                "Recarga la tabla: quizá lo borraste o vaciaste la caja de arena (lab_experimentos).",
                "qdrant",
                estado_http=404,
            )
        if r.status_code == 404:
            raise ErrorLab(
                f"Qdrant dice que no existe: {error}",
                "Ve al Panel de control (#inicio) y pulsa 'Preparar datos de práctica'.",
                "qdrant",
                estado_http=409,
            )
        if r.status_code in (400, 422):
            # Qdrant rechazó los datos (p. ej. un id que no es UUID ni entero): es un fallo de la petición, no del servicio.
            raise ErrorLab(
                f"Qdrant rechazó la petición ({r.status_code}): {error}",
                "Revisa el dato enviado: los ids de Qdrant son un UUID (como 93dc9abe-361e-...) o un número entero.",
                "qdrant",
                400,
            )
        raise ErrorLab(f"Qdrant respondió con un error ({r.status_code}): {error}", ARREGLO_QDRANT, "qdrant", 502)
    return datos, registro


def validar_coleccion(coleccion: str, escritura: bool = False) -> str:
    if coleccion not in COLECCIONES_VISIBLES:
        raise ErrorLab(
            f"La estación solo enseña {', '.join(COLECCIONES_VISIBLES)} (pediste '{coleccion}').",
            "Elige una de las colecciones del laboratorio.", "qdrant", 400)
    if escritura and coleccion != COLECCION_EXP:
        raise ErrorLab(
            f"'{coleccion}' es de solo lectura: la usan todas las estaciones.",
            f"Inserta y borra en '{COLECCION_EXP}', tu colección de pruebas.", "qdrant", 400)
    return coleccion


def existe(coleccion: str) -> tuple[bool, dict]:
    datos, reg = rest("GET", f"/collections/{coleccion}/exists")
    return bool((datos.get("result") or {}).get("exists")), reg


def asegurar_experimentos() -> list[dict]:
    """Crea lab_experimentos (1024 dims, coseno) si no existe. Devuelve los registros de lo que hizo."""
    hay, reg = existe(COLECCION_EXP)
    registros = [reg]
    if not hay:
        _, reg2 = rest("PUT", f"/collections/{COLECCION_EXP}",
                       {"vectors": {"size": DIMENSIONES, "distance": "Cosine"}})
        registros.append(reg2)
    return registros


def filtro_fuente(fuente: str | None) -> dict | None:
    if not fuente:
        return None
    return {"must": [{"key": "fuente", "match": {"value": fuente}}]}


def contar(coleccion: str, filtro: dict | None = None) -> tuple[int, dict]:
    cuerpo: dict = {"exact": True}
    if filtro:
        cuerpo["filter"] = filtro
    datos, reg = rest("POST", f"/collections/{coleccion}/points/count", cuerpo)
    return int((datos.get("result") or {}).get("count", 0)), reg


def id_para_texto(texto: str) -> str:
    """Id estable: el mismo texto da siempre el mismo id → insertarlo dos veces lo sobrescribe (upsert)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{COLECCION_EXP}::{texto}"))


def upsert_texto(texto: str, fuente: str, origen: str) -> dict:
    """Calcula el embedding de `texto` y lo guarda en lab_experimentos. Devuelve todo lo ocurrido."""
    texto = texto.strip()
    if not texto:
        raise ErrorLab("Escribe algún texto para guardarlo.", "", "", 400)
    t = time.perf_counter()
    v = embed_uno(texto)
    ms_embed = _ms(t)
    registros = asegurar_experimentos()
    antes, reg = contar(COLECCION_EXP)
    registros.append(reg)
    ident = id_para_texto(texto)
    payload = {
        "texto": texto,
        "fuente": fuente,
        "origen": origen,
        "caracteres": len(texto),
        "creado": datetime.now().isoformat(timespec="seconds"),
    }
    vector = [_r(x) for x in v]
    _, reg = rest("PUT", f"/collections/{COLECCION_EXP}/points", {"points": [{"id": ident, "vector": vector, "payload": payload}]},
                  params={"wait": "true"})
    registros.append(reg)
    despues, reg = contar(COLECCION_EXP)
    registros.append(reg)
    return {
        "coleccion": COLECCION_EXP,
        "id": ident,
        "vector": vector,
        "payload": payload,
        "norma": _r(np.linalg.norm(v)),
        "conteo_antes": antes,
        "conteo_despues": despues,
        "nuevo": despues > antes,
        "ms_embed": ms_embed,
        "registros": registros,
    }


def fila_de_punto(p: dict) -> dict:
    payload = p.get("payload") or {}
    v = p.get("vector") or []
    if isinstance(v, dict):  # vectores con nombre (no se usan aquí, pero por si acaso)
        v = next(iter(v.values()), [])
    return {
        "id": str(p.get("id")),
        "fuente": payload.get("fuente", ""),
        "seccion": payload.get("seccion", ""),
        "clave": payload.get("id", ""),
        "origen": payload.get("origen", ""),
        "creado": payload.get("creado", ""),
        "texto": payload.get("texto", ""),
        "mini": [_r(x, 4) for x in v[:MINI]],
        "norma": _r(np.linalg.norm(v)) if len(v) else None,
    }


def fuentes_de(coleccion: str) -> list[str]:
    fuentes: set[str] = set()
    offset = None
    while True:
        cuerpo: dict = {"limit": 256, "with_payload": ["fuente"], "with_vector": False}
        if offset is not None:
            cuerpo["offset"] = offset
        datos, _ = rest("POST", f"/collections/{coleccion}/points/scroll", cuerpo)
        res = datos.get("result") or {}
        for p in res.get("points", []):
            f = (p.get("payload") or {}).get("fuente")
            if f:
                fuentes.add(f)
        offset = res.get("next_page_offset")
        if offset is None:
            return sorted(fuentes)


# ----------------------------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------------------------
@router.get("/colecciones")
def colecciones():
    """Información de lab_nebula y lab_experimentos tal como la da Qdrant (GET /collections/{nombre})."""
    datos_todas, reg_todas = rest("GET", "/collections")
    nombres = sorted(c["name"] for c in (datos_todas.get("result") or {}).get("collections", []))
    salida = []
    registro_info = None
    for c in COLECCIONES_VISIBLES:
        if c not in nombres:
            salida.append({"nombre": c, "existe": False, "puntos": 0, "solo_lectura": c != COLECCION_EXP, "fuentes": []})
            continue
        info, reg = rest("GET", f"/collections/{c}")
        if c == COLECCION_LAB or registro_info is None:
            registro_info = reg
        r = info.get("result") or {}
        cfg = r.get("config") or {}
        vec = (cfg.get("params") or {}).get("vectors") or {}
        hnsw = cfg.get("hnsw_config") or {}
        opt = cfg.get("optimizer_config") or {}
        salida.append({
            "nombre": c,
            "existe": True,
            "solo_lectura": c != COLECCION_EXP,
            "puntos": r.get("points_count") or 0,
            "vectores_indexados": r.get("indexed_vectors_count") or 0,
            "segmentos": r.get("segments_count"),
            "estado": r.get("status"),
            "dimensiones": vec.get("size"),
            "distancia": vec.get("distance"),
            "hnsw": {"m": hnsw.get("m"), "ef_construct": hnsw.get("ef_construct"),
                     "full_scan_threshold": hnsw.get("full_scan_threshold")},
            "indexing_threshold": opt.get("indexing_threshold"),
            "fuentes": fuentes_de(c),
        })
    return {
        "colecciones": salida,
        "todas": [{"nombre": n, "del_laboratorio": n.startswith("lab_")} for n in nombres],
        "dashboard": f"{URL_MOSTRAR}/dashboard",
        "registros": [reg_todas] + ([registro_info] if registro_info else []),
    }


class PeticionPuntos(BaseModel):
    coleccion: str = COLECCION_LAB
    limite: int = Field(10, ge=1, le=100)
    offset: str | int | None = None
    fuente: str | None = None


@router.post("/puntos")
def puntos(p: PeticionPuntos):
    """Una página de puntos (POST /collections/{c}/points/scroll), con filtro opcional por fuente."""
    c = validar_coleccion(p.coleccion)
    hay, _ = existe(c)
    if not hay:
        if c == COLECCION_LAB:
            raise ErrorLab("La colección lab_nebula todavía no existe.",
                           "Ve al Panel de control (#inicio) y pulsa 'Preparar datos de práctica'.", "qdrant", 409)
        return {"coleccion": c, "existe": False, "filas": [], "siguiente": None, "total": 0, "total_coleccion": 0,
                "registros": [], "filtro": None}
    filtro = filtro_fuente(p.fuente)
    cuerpo: dict = {"limit": p.limite, "with_payload": True, "with_vector": True}
    if p.offset is not None and p.offset != "":
        cuerpo["offset"] = p.offset
    if filtro:
        cuerpo["filter"] = filtro
    datos, reg_scroll = rest("POST", f"/collections/{c}/points/scroll", cuerpo)
    res = datos.get("result") or {}
    total, reg_count = contar(c, filtro)
    total_coleccion = total if not filtro else contar(c)[0]
    return {
        "coleccion": c,
        "existe": True,
        "filas": [fila_de_punto(pt) for pt in res.get("points", [])],
        "siguiente": res.get("next_page_offset"),
        "total": total,
        "total_coleccion": total_coleccion,
        "filtro": filtro,
        "registros": [reg_scroll, reg_count],
    }


@router.get("/punto")
def punto(coleccion: str, id: str):
    """Un punto completo (GET /collections/{c}/points/{id}): payload y los 1024 números del vector."""
    c = validar_coleccion(coleccion)
    datos, reg = rest("GET", f"/collections/{c}/points/{quote(id, safe='')}")
    pt = datos.get("result") or {}
    v = pt.get("vector") or []
    if isinstance(v, dict):
        v = next(iter(v.values()), [])
    return {
        "coleccion": c,
        "id": str(pt.get("id")),
        "payload": pt.get("payload") or {},
        "vector": [_r(x) for x in v],
        "norma": _r(np.linalg.norm(v)) if len(v) else None,
        "dimensiones": len(v),
        "registro": reg,
    }


class PeticionInsertar(BaseModel):
    texto: str = Field(..., min_length=1, max_length=2000)
    fuente: str = Field("mis_textos", min_length=1, max_length=60)


@router.post("/insertar")
def insertar(p: PeticionInsertar):
    """Embedding con bge-m3 + upsert (PUT /collections/lab_experimentos/points?wait=true)."""
    r = upsert_texto(p.texto, p.fuente.strip() or "mis_textos", "qdrant")
    r["fila"] = fila_de_punto({"id": r["id"], "payload": r["payload"], "vector": r["vector"]})
    return r


class PeticionBorrar(BaseModel):
    id: str = Field(..., min_length=1, max_length=80)


@router.post("/borrar")
def borrar(p: PeticionBorrar):
    """Borra un punto de lab_experimentos (POST /collections/lab_experimentos/points/delete?wait=true)."""
    hay, reg0 = existe(COLECCION_EXP)
    if not hay:
        raise ErrorLab("Todavía no tienes puntos propios.", "Inserta un texto primero.", "qdrant", 404)
    antes, reg1 = contar(COLECCION_EXP)
    _, reg2 = rest("POST", f"/collections/{COLECCION_EXP}/points/delete", {"points": [p.id]}, params={"wait": "true"})
    despues, reg3 = contar(COLECCION_EXP)
    return {"coleccion": COLECCION_EXP, "id": p.id, "conteo_antes": antes, "conteo_despues": despues,
            "borrado": despues < antes, "registros": [reg1, reg2, reg3]}


@router.post("/vaciar")
def vaciar():
    """Borra la colección lab_experimentos entera (DELETE /collections/lab_experimentos)."""
    hay, _ = existe(COLECCION_EXP)
    if not hay:
        return {"coleccion": COLECCION_EXP, "borrada": False, "registros": []}
    _, reg = rest("DELETE", f"/collections/{COLECCION_EXP}")
    return {"coleccion": COLECCION_EXP, "borrada": True, "registros": [reg]}
