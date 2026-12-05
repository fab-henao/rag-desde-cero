"""Experimentos extra de la estación DENTRO DE QDRANT (#qdrant) — prefijo /api/qdrant_extra.

Cada endpoint hace el experimento de verdad contra Qdrant (y Ollama cuando hace falta) y devuelve las
cifras medidas más los `registros` (petición REST → respuesta, con vectores recortados) que el alumno ve.

Colecciones que crea (todas con prefijo lab_qdrant_, CONTRATO.md §5; nunca toca lab_nebula):
  lab_qdrant_metrica_{cos,dot,euc,man}[_esc]   N3.19  mismas 40 vectores de bge-m3 con 4 métricas (y escalados)
  lab_qdrant_34_{cos,dot}                       N3.19  el vector [3, 4] en Cosine vs Dot
  lab_qdrant_escala_{n}_{dims}                  N3.10  sintéticos agrupados: exacta vs HNSW según N
  lab_qdrant_umbral_{dims}                      N3.20  tandas hasta cruzar indexing_threshold
  lab_qdrant_filtros                            N4.15 / N6.12  copia de lab_nebula + menú 2023 + documento de RR. HH.
  lab_qdrant_selec_{sin,despues,antes}          N5.47  selectividad del filtro e índice de payload
  lab_qdrant_lotes                              N4.13  ingesta por lotes, wait true/false
  lab_qdrant_modelo_{modelo}                    N5.04  recall del índice vs hit@3 por modelo
  lab_qdrant_actualizar_{estrategia}            N6.05  actualizar un documento con 3 estrategias
  lab_qdrant_segmentos                          N6.10  insertar miles, borrar la mitad, ver el optimizador
Las búsquedas sobre lab_nebula (postfiltro, group_by, recomendación) son de solo lectura.
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import uuid
from typing import Literal

import httpx
import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from comun import config
from comun.llm import embed as _embed_modelo
from comun.texto import trocear_documentos
from laboratorio.api.qdrant_vista import recortar, rest
from laboratorio.compartido import (
    ARREGLO_QDRANT,
    COLECCION_LAB,
    ErrorLab,
    cliente,
    con_ollama,
    embed_uno,
    embed_varios,
    puntos_coleccion,
    url_rapida,
)

router = APIRouter(prefix="/qdrant_extra", tags=["qdrant (experimentos extra)"])

PREFIJO = "lab_qdrant_"
_http = httpx.Client(base_url=url_rapida(config.QDRANT_URL), timeout=60)
_lock_construir = threading.Lock()
_cache_emb: dict[tuple[str, str], np.ndarray] = {}


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 2)


def _r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def _recorta(s: str, n: int = 170) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def _nombre(sufijo: str) -> str:
    nombre = PREFIJO + re.sub(r"[^a-z0-9_]+", "_", sufijo.lower()).strip("_")
    assert nombre.startswith("lab_")
    return nombre


# ----------------------------------------------------------------------------------------------
# Qdrant: cliente rápido (gRPC) para cargas grandes; REST (con registro) para lo que se enseña
# ----------------------------------------------------------------------------------------------
_grpc = {"cliente": None, "falla": False}


def _qc_carga():
    """Cliente para subir miles de vectores. gRPC (puerto 6334) es binario y ~10× más rápido que JSON;
    si no responde, se usa el cliente REST compartido."""
    if _grpc["falla"]:
        return cliente()
    if _grpc["cliente"] is None:
        from qdrant_client import QdrantClient

        _grpc["cliente"] = QdrantClient(url=url_rapida(config.QDRANT_URL), prefer_grpc=True, grpc_port=6334, timeout=180)
    return _grpc["cliente"]


def _subir(nombre: str, vectores: np.ndarray, ids: list | None = None, payloads: list[dict] | None = None,
           lote: int = 512) -> float:
    """Sube vectores (sin registro: son miles). Devuelve los ms que tardó."""
    t = time.perf_counter()
    ids = list(ids) if ids is not None else list(range(len(vectores)))
    try:
        _qc_carga().upload_collection(nombre, vectors=np.asarray(vectores, dtype=np.float32), ids=ids,
                                      payload=payloads, batch_size=lote, wait=True)
    except Exception as exc:  # noqa: BLE001
        if not _grpc["falla"] and "grpc" in f"{type(exc).__module__} {exc}".lower():
            _grpc["falla"] = True
            return _subir(nombre, vectores, ids, payloads, lote)
        raise ErrorLab(f"No pude subir los vectores a Qdrant: {exc}", ARREGLO_QDRANT, "qdrant") from exc
    return _ms(t)


def _existe(nombre: str) -> bool:
    datos, _ = rest("GET", f"/collections/{nombre}/exists")
    return bool((datos.get("result") or {}).get("exists"))


def _borrar(nombre: str) -> dict | None:
    if not nombre.startswith(PREFIJO):
        raise ErrorLab("Solo borro colecciones de experimentos (lab_qdrant_*).", "", "qdrant", 400)
    if _existe(nombre):
        _, reg = rest("DELETE", f"/collections/{nombre}")
        return reg
    return None


def _crear(nombre: str, dims: int, distancia: str = "Cosine", hnsw: dict | None = None,
           optimizadores: dict | None = None) -> dict:
    """(Re)crea una colección de experimento. Devuelve el registro del PUT."""
    _borrar(nombre)
    cuerpo: dict = {"vectors": {"size": dims, "distance": distancia}}
    if hnsw:
        cuerpo["hnsw_config"] = hnsw
    if optimizadores:
        cuerpo["optimizers_config"] = optimizadores
    _, reg = rest("PUT", f"/collections/{nombre}", cuerpo)
    return reg


def _contar(nombre: str, filtro: dict | None = None) -> int:
    cuerpo: dict = {"exact": True}
    if filtro:
        cuerpo["filter"] = filtro
    datos, _ = rest("POST", f"/collections/{nombre}/points/count", cuerpo)
    return int((datos.get("result") or {}).get("count", 0))


def _info(nombre: str) -> tuple[dict, dict]:
    datos, reg = rest("GET", f"/collections/{nombre}")
    r = datos.get("result") or {}
    cfg = r.get("config") or {}
    opt = r.get("optimizer_status")
    return {
        "nombre": nombre,
        "puntos": r.get("points_count") or 0,
        "indexados": r.get("indexed_vectors_count") or 0,
        "segmentos": r.get("segments_count"),
        "estado": r.get("status"),
        "optimizador": opt if isinstance(opt, str) else json.dumps(opt, ensure_ascii=False),
        "dimensiones": ((cfg.get("params") or {}).get("vectors") or {}).get("size"),
        "indexing_threshold": (cfg.get("optimizer_config") or {}).get("indexing_threshold"),
        "hnsw": cfg.get("hnsw_config"),
    }, reg


def _esperar_verde(nombre: str, indexados_min: int = 0, limite_s: float = 180) -> float:
    """Espera a que el optimizador termine (status green y, si se pide, el grafo construido). Devuelve ms."""
    t = time.perf_counter()
    while True:
        info, _ = _info(nombre)
        if info["estado"] == "green" and info["indexados"] >= indexados_min:
            return _ms(t)
        if time.perf_counter() - t > limite_s:
            raise ErrorLab(f"Qdrant sigue optimizando '{nombre}' tras {limite_s:.0f} s (estado {info['estado']}).",
                           "Espera un poco y vuelve a intentarlo; mira 'docker stats' por si falta memoria.", "qdrant", 504)
        time.sleep(0.25)


def _consultar(nombre: str, vector, limite: int = 5, filtro: dict | None = None, params: dict | None = None,
               with_payload=True, registrar: bool = True):
    cuerpo: dict = {"query": vector if isinstance(vector, dict) else [_r(x, 6) for x in vector],
                    "limit": limite, "with_payload": with_payload}
    if filtro:
        cuerpo["filter"] = filtro
    if params:
        cuerpo["params"] = params
    if registrar:
        datos, reg = rest("POST", f"/collections/{nombre}/points/query", cuerpo)
    else:
        r = _http.post(f"/collections/{nombre}/points/query", json=cuerpo)
        if r.status_code >= 400:
            raise ErrorLab(f"Qdrant respondió {r.status_code}: {r.text[:200]}", ARREGLO_QDRANT, "qdrant", 502)
        datos, reg = r.json(), None
    return (datos.get("result") or {}).get("points", []), datos, reg


def _fila(p: dict, extra: tuple[str, ...] = ()) -> dict:
    pl = p.get("payload") or {}
    fila = {"id": str(p.get("id")), "score": _r(p.get("score", 0), 5), "fuente": pl.get("fuente", ""),
            "seccion": pl.get("seccion", ""), "texto": _recorta(pl.get("texto", ""))}
    for k in extra:
        fila[k] = pl.get(k)
    return fila


def _lab() -> dict:
    """lab_nebula (solo lectura): puntos + matriz de vectores."""
    return puntos_coleccion(COLECCION_LAB)


# ----------------------------------------------------------------------------------------------
# Datos sintéticos agrupados (como embeddings: hay "temas" y los vectores se apiñan alrededor)
# ----------------------------------------------------------------------------------------------
def _centros(d: int, grupos: int = 50, semilla: int = 7) -> np.ndarray:
    return np.random.default_rng(semilla + d).standard_normal((grupos, d)).astype(np.float32)


def _sinteticos(n: int, d: int, semilla: int = 7, ruido: float = 0.6) -> np.ndarray:
    c = _centros(d)
    rng = np.random.default_rng(semilla * 1000 + d + n)
    x = c[rng.integers(0, len(c), n)] + ruido * rng.standard_normal((n, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def _consultas_sint(d: int, nq: int = 100) -> np.ndarray:
    c = _centros(d)
    rng = np.random.default_rng(99 + d)
    q = c[rng.integers(0, len(c), nq)] + 0.6 * rng.standard_normal((nq, d)).astype(np.float32)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _embed_cache(textos: list[str], modelo: str) -> np.ndarray:
    faltan = [t for t in textos if (modelo, t) not in _cache_emb]
    if faltan:
        with con_ollama():
            for i in range(0, len(faltan), 32):
                grupo = faltan[i: i + 32]
                vs = embed_varios(grupo) if modelo == config.MODELO_EMBEDDINGS else _embed_modelo(grupo, modelo=modelo)
                for t, v in zip(grupo, vs):
                    _cache_emb[(modelo, t)] = np.asarray(v, dtype=np.float32)
    return np.stack([_cache_emb[(modelo, t)] for t in textos])


# ==============================================================================================
# N0.04 · Dónde viven estos datos (Docker)
# ==============================================================================================
def _docker(*args: str, limite: float = 8) -> tuple[int, str]:
    try:
        r = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=limite, encoding="utf-8",
                           errors="replace")
        return r.returncode, (r.stdout or r.stderr).strip()
    except FileNotFoundError:
        return 127, "No encuentro el comando 'docker' en este equipo."
    except subprocess.TimeoutExpired:
        return 124, "Docker no respondió a tiempo."


def _tamanos_storage() -> dict | None:
    cod, salida = _docker("exec", "qdrant", "sh", "-c", "du -sk /qdrant/storage; du -sk /qdrant/storage/collections/* 2>/dev/null")
    if cod != 0:
        return None
    total = None
    colecciones = []
    for linea in salida.splitlines():
        partes = linea.split(None, 1)
        if len(partes) != 2 or not partes[0].isdigit():
            continue
        kb, ruta = int(partes[0]), partes[1]
        if ruta.rstrip("/") == "/qdrant/storage":
            total = kb
        else:
            colecciones.append({"nombre": ruta.rsplit("/", 1)[-1], "kb": kb})
    colecciones.sort(key=lambda c: -c["kb"])
    return {"total_kb": total, "colecciones": colecciones}


@router.get("/docker")
def docker_estado():
    """Estado del contenedor 'qdrant' y de su volumen (docker inspect + du dentro del contenedor). Solo lectura."""
    cod, salida = _docker("inspect", "qdrant")
    if cod != 0:
        return {"docker": cod != 127, "contenedor": None, "mensaje": salida[:300],
                "comando": "docker inspect qdrant"}
    try:
        c = json.loads(salida)[0]
    except (ValueError, IndexError):
        return {"docker": True, "contenedor": None, "mensaje": "No pude leer la salida de docker inspect."}
    estado = c.get("State") or {}
    montajes = [{"tipo": m.get("Type"), "nombre": m.get("Name"), "destino": m.get("Destination"),
                 "origen": m.get("Source")} for m in c.get("Mounts") or []]
    puertos = []
    for interno, ligados in ((c.get("NetworkSettings") or {}).get("Ports") or {}).items():
        for l in ligados or []:
            puertos.append({"contenedor": interno, "pc": f"{l.get('HostIp') or '0.0.0.0'}:{l.get('HostPort')}"})
    volumen = next((m for m in montajes if m["tipo"] == "volume"), None)
    info_vol = None
    if volumen:
        cv, sv = _docker("volume", "inspect", volumen["nombre"])
        if cv == 0:
            try:
                v = json.loads(sv)[0]
                info_vol = {"nombre": v.get("Name"), "creado": v.get("CreatedAt"), "driver": v.get("Driver"),
                            "proyecto": (v.get("Labels") or {}).get("com.docker.compose.project")}
            except (ValueError, IndexError):
                pass
    return {
        "docker": True,
        "contenedor": {
            "nombre": (c.get("Name") or "").lstrip("/"),
            "imagen": (c.get("Config") or {}).get("Image"),
            "estado": estado.get("Status"),
            "iniciado": estado.get("StartedAt"),
            "reinicios": c.get("RestartCount"),
            "politica_reinicio": ((c.get("HostConfig") or {}).get("RestartPolicy") or {}).get("Name"),
        },
        "montajes": montajes,
        "puertos": puertos,
        "volumen": info_vol,
        "almacenamiento": _tamanos_storage(),
        "comandos": ["docker inspect qdrant", "docker exec qdrant du -sk /qdrant/storage"],
    }


# ==============================================================================================
# N3.19 · Si cambias la métrica → pasa esto
# ==============================================================================================
METRICAS = {
    "cos": {"distancia": "Cosine", "nombre": "Coseno", "sentido": "mayor", "glosario": "coseno"},
    "dot": {"distancia": "Dot", "nombre": "Producto punto", "sentido": "mayor", "glosario": "producto-punto"},
    "euc": {"distancia": "Euclid", "nombre": "Euclidiana", "sentido": "menor", "glosario": "distancia-euclidiana"},
    "man": {"distancia": "Manhattan", "nombre": "Manhattan", "sentido": "menor", "glosario": "distancia-manhattan"},
}


def _factores(n: int) -> np.ndarray:
    rng = np.random.default_rng(2024)
    return np.exp(rng.uniform(np.log(0.3), np.log(3.0), n)).astype(np.float32)


def _asegurar_metricas(escalar: bool) -> tuple[list[str], float | None]:
    lab = _lab()
    n = len(lab["puntos"])
    base = lab["matriz"].astype(np.float32)
    fac = _factores(n) if escalar else np.ones(n, dtype=np.float32)
    vectores = base * fac[:, None]
    creadas = []
    t = time.perf_counter()
    with _lock_construir:
        for clave, m in METRICAS.items():
            nombre = _nombre(f"metrica_{clave}{'_esc' if escalar else ''}")
            if _existe(nombre) and _contar(nombre) == n:
                continue
            _crear(nombre, base.shape[1], m["distancia"])
            payloads = [{"fuente": p["fuente"], "seccion": p["seccion"], "texto": p["texto"], "clave": p["clave"],
                         "factor": _r(f, 3)} for p, f in zip(lab["puntos"], fac)]
            _subir(nombre, vectores, ids=[p["id"] for p in lab["puntos"]], payloads=payloads)
            creadas.append(nombre)
    return creadas, (_ms(t) if creadas else None)


def _puntajes_numpy(clave: str, V: np.ndarray, q: np.ndarray) -> np.ndarray:
    if clave == "cos":
        return (V @ q) / (np.linalg.norm(V, axis=1) * np.linalg.norm(q))
    if clave == "dot":
        return V @ q
    if clave == "euc":
        return np.linalg.norm(V - q, axis=1)
    return np.abs(V - q).sum(axis=1)


class PeticionMetricas(BaseModel):
    pregunta: str = Field("¿Tienen leche de avena?", min_length=1, max_length=300)
    escalar: bool = False


@router.post("/metricas")
def metricas(p: PeticionMetricas):
    """La misma pregunta en 4 colecciones (Cosine, Dot, Euclid, Manhattan) con los mismos vectores de bge-m3.
    Con `escalar`, también en copias cuyos vectores se multiplicaron por un factor al azar (0,3×–3×)."""
    creadas, ms_crear = _asegurar_metricas(False)
    if p.escalar:
        c2, ms2 = _asegurar_metricas(True)
        creadas += c2
        ms_crear = (ms_crear or 0) + (ms2 or 0) if (ms_crear or ms2) else None
    t = time.perf_counter()
    q = embed_uno(p.pregunta).astype(np.float64)
    ms_embed = _ms(t)
    lab = _lab()
    ids = [pt["id"] for pt in lab["puntos"]]
    base = lab["matriz"].astype(np.float64)
    fac = _factores(len(ids)).astype(np.float64)
    salida = []
    registro = None
    for clave, m in METRICAS.items():
        fila = {"clave": clave, **m}
        for variante in (["normal", "escalado"] if p.escalar else ["normal"]):
            nombre = _nombre(f"metrica_{clave}{'_esc' if variante == 'escalado' else ''}")
            pts, datos, reg = _consultar(nombre, q, 5, with_payload=["fuente", "seccion", "texto", "factor"])
            if clave == "euc" and variante == "normal":
                registro = reg
            V = base * (fac[:, None] if variante == "escalado" else 1.0)
            punt = _puntajes_numpy(clave, V, q)
            orden = np.argsort(-punt if m["sentido"] == "mayor" else punt)[:5]
            top = [_fila(x, ("factor",)) for x in pts]
            fila[variante] = {
                "coleccion": nombre,
                "top": top,
                "ms_qdrant": _r((datos.get("time") or 0) * 1000, 3),
                "numpy_top": [ids[i] for i in orden],
                "numpy_scores": [_r(punt[i], 5) for i in orden],
                "coincide_numpy": [ids[i] for i in orden] == [x["id"] for x in top],
            }
        if p.escalar:
            a = [x["id"] for x in fila["normal"]["top"]]
            b = [x["id"] for x in fila["escalado"]["top"]]
            fila["cambia_orden"] = a != b
            fila["comunes"] = len(set(a) & set(b))
        salida.append(fila)
    return {"pregunta": p.pregunta, "escalar": p.escalar, "metricas": salida, "ms_embed": ms_embed,
            "colecciones_creadas": creadas, "ms_crear": ms_crear, "registro": registro,
            "factores": {"min": 0.3, "max": 3.0}}


@router.post("/metricas/tres_cuatro")
def tres_cuatro():
    """Inserta el vector [3, 4] en una colección Cosine y en otra Dot y lo vuelve a leer (with_vector)."""
    salida = []
    for clave, distancia in (("cos", "Cosine"), ("dot", "Dot")):
        nombre = _nombre(f"34_{clave}")
        reg_crear = _crear(nombre, 2, distancia)
        _, reg_put = rest("PUT", f"/collections/{nombre}/points", {"points": [{"id": 1, "vector": [3, 4], "payload": {"nota": "enviado [3, 4]"}}]},
                          params={"wait": "true"})
        datos, reg_get = rest("GET", f"/collections/{nombre}/points/1")
        leido = (datos.get("result") or {}).get("vector")
        salida.append({"distancia": distancia, "coleccion": nombre, "enviado": [3, 4], "leido": leido,
                       "registros": [reg_crear, reg_put, reg_get]})
    return {"colecciones": salida}


# ==============================================================================================
# N3.10 · Exacta vs aproximada (HNSW) según N
# ==============================================================================================
class PeticionEscala(BaseModel):
    n: Literal[1000, 10000, 100000] = 1000
    dims: Literal[1024, 768] = 1024
    hnsw_ef: int | None = Field(None, ge=1, le=512)
    consultas: int = Field(100, ge=10, le=200)


@router.post("/escala")
def escala(p: PeticionEscala):
    """Construye (o reutiliza) una colección sintética agrupada de N vectores con el grafo HNSW forzado y lanza
    las mismas consultas con exact=true y con HNSW. Devuelve latencias y recall@10."""
    nombre = _nombre(f"escala_{p.n}_{p.dims}")
    construida = False
    ms_subir = ms_indice = None
    with _lock_construir:
        if not (_existe(nombre) and _contar(nombre) == p.n and _info(nombre)[0]["indexados"] >= p.n * 0.98):
            x = _sinteticos(p.n, p.dims)
            # indexing_threshold=1 KB obliga a construir el grafo aunque N sea pequeño (por defecto Qdrant
            # no lo haría por debajo de ~10 MB de vectores por segmento: mira el experimento del umbral).
            _crear(nombre, p.dims, "Cosine", hnsw={"m": 16, "ef_construct": 100},
                   optimizadores={"indexing_threshold": 1})
            ms_subir = _subir(nombre, x)
            ms_indice = _esperar_verde(nombre, int(p.n * 0.98))
            construida = True
    info, _ = _info(nombre)
    qs = _consultas_sint(p.dims, p.consultas)
    ex_ms, an_ms, ex_srv, an_srv, recall = [], [], [], [], []
    params_hnsw: dict = {"exact": False}
    if p.hnsw_ef:
        params_hnsw["hnsw_ef"] = p.hnsw_ef
    reg_ex = reg_an = None
    for i, q in enumerate(qs):
        t = time.perf_counter()
        pts_e, d_e, r_e = _consultar(nombre, q, 10, params={"exact": True}, with_payload=False, registrar=(i == 0))
        ex_ms.append(_ms(t))
        t = time.perf_counter()
        pts_a, d_a, r_a = _consultar(nombre, q, 10, params=params_hnsw, with_payload=False, registrar=(i == 0))
        an_ms.append(_ms(t))
        if i == 0:
            reg_ex, reg_an = r_e, r_a
        ex_srv.append((d_e.get("time") or 0) * 1000)
        an_srv.append((d_a.get("time") or 0) * 1000)
        recall.append(len({x["id"] for x in pts_e} & {x["id"] for x in pts_a}) / 10)

    def resumen(ms, srv):
        return {"ms_media": _r(np.mean(ms), 3), "ms_p95": _r(np.percentile(ms, 95), 3),
                "ms_servidor_media": _r(np.mean(srv), 3)}

    return {
        "n": p.n, "dims": p.dims, "coleccion": nombre, "consultas": p.consultas, "hnsw_ef": p.hnsw_ef,
        "construida_ahora": construida, "ms_subir": ms_subir, "ms_indice": ms_indice,
        "indexados": info["indexados"], "segmentos": info["segmentos"],
        "exacta": resumen(ex_ms, ex_srv), "hnsw": resumen(an_ms, an_srv),
        "recall10": _r(np.mean(recall), 4), "recall_min": _r(np.min(recall), 2),
        "mb_vectores": _r(p.n * p.dims * 4 / 1e6, 1),
        "registros": [reg_ex, reg_an],
    }


# ==============================================================================================
# N3.20 · Umbral de indexado: tandas hasta que Qdrant construye el grafo
# ==============================================================================================
_umbral_total: dict[int, int] = {}


class PeticionUmbral(BaseModel):
    dims: Literal[1024, 768] = 1024
    reiniciar: bool = False
    tamano: int = Field(2500, ge=100, le=10000)


def _estado_umbral(nombre: str, dims: int) -> dict:
    info, reg = _info(nombre)
    umbral_kb = info["indexing_threshold"] or 10000
    seg = max(1, info["segmentos"] or 1)
    por_seg = info["puntos"] / seg
    return {**info, "registro": reg, "kb_por_vector": dims * 4 / 1024,
            "puntos_por_segmento": _r(por_seg, 1),
            "kb_por_segmento": _r(por_seg * dims * 4 / 1024, 1),
            "umbral_kb": umbral_kb,
            "puntos_para_cruzar_por_segmento": int(np.ceil(umbral_kb * 1024 / (dims * 4)))}


@router.post("/umbral/tanda")
def umbral_tanda(p: PeticionUmbral):
    """Añade una tanda de vectores sintéticos a lab_qdrant_umbral_{dims} (configuración por defecto de Qdrant)."""
    nombre = _nombre(f"umbral_{p.dims}")
    with _lock_construir:
        if p.reiniciar or not _existe(nombre):
            _crear(nombre, p.dims, "Cosine")
            _umbral_total[p.dims] = 0
        total = _contar(nombre)
        rng = np.random.default_rng(total + p.dims)
        x = rng.standard_normal((p.tamano, p.dims)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        ms = _subir(nombre, x, ids=list(range(total, total + p.tamano)))
    return {"tanda": p.tamano, "ms_subir": ms, **_estado_umbral(nombre, p.dims)}


@router.get("/umbral/estado")
def umbral_estado(dims: int = 1024):
    nombre = _nombre(f"umbral_{dims}")
    if not _existe(nombre):
        return {"existe": False, "puntos": 0, "indexados": 0}
    return {"existe": True, **_estado_umbral(nombre, dims)}


# ==============================================================================================
# Panel 03 · filtros: postfiltro vs query_filter (N3.21)
# ==============================================================================================
def _filtro_igual(clave: str, valor) -> dict:
    return {"must": [{"key": clave, "match": {"value": valor}}]}


class PeticionPostfiltro(BaseModel):
    pregunta: str = Field("¿Qué bebidas frías hay?", min_length=1, max_length=300)
    fuente: str = "menu.md"
    k: int = Field(5, ge=1, le=20)


@router.post("/filtro/postfiltro")
def postfiltro(p: PeticionPostfiltro):
    """Top-k sin filtro → filtrar en Python (postfiltro) frente a pedirle el filtro a Qdrant (query_filter)."""
    lab = _lab()
    if p.fuente not in lab["fuentes"]:
        raise ErrorLab(f"No hay ninguna fuente '{p.fuente}' en lab_nebula.", f"Usa una de: {', '.join(lab['fuentes'])}", "qdrant", 400)
    q = embed_uno(p.pregunta)
    pts, _, reg_sin = _consultar(COLECCION_LAB, q, p.k, with_payload=["fuente", "seccion", "texto"])
    sin = [_fila(x) for x in pts]
    post = [x for x in sin if x["fuente"] == p.fuente]
    filtro = _filtro_igual("fuente", p.fuente)
    pts2, _, reg_con = _consultar(COLECCION_LAB, q, p.k, filtro=filtro, with_payload=["fuente", "seccion", "texto"])
    datos, reg_count = rest("POST", f"/collections/{COLECCION_LAB}/points/count", {"exact": True, "filter": filtro})
    return {"pregunta": p.pregunta, "fuente": p.fuente, "k": p.k, "sin_filtro": sin, "postfiltro": post,
            "con_filtro": [_fila(x) for x in pts2], "cumplen": (datos.get("result") or {}).get("count", 0),
            "total": len(lab["puntos"]), "filtro": filtro, "registros": [reg_sin, reg_con, reg_count]}


# ==============================================================================================
# Panel 03 · menú 2023 vs vigente (N4.15) y acceso por rol (N6.12) — colección lab_qdrant_filtros
# ==============================================================================================
MENU_2023 = """# Carta de Nébula Café (temporada 2023)

Precios en pesos chilenos, IVA incluido. Carta antigua, ya no vigente.

## Cafés clásicos

| Bebida | Precio |
|---|---|
| Espresso | $1.400 |
| Americano | $1.700 |
| Cortado | $1.800 |
| Capuccino | $2.300 |
| Latte | $2.400 |

## Bebidas de autor

- **Café Aurora**: espresso, leche de avena, cardamomo y miel de ulmo. Es la bebida más vendida de la cadena. Precio: $3.100.
- **Eclipse**: cold brew con agua tónica y piel de naranja, servido con hielo. Precio: $2.900.
- **Agujero Negro**: doble espresso con un toque de chocolate amargo 85 %. Precio: $2.600.

## Comida

- **Sándwich Saturno**: pan de masa madre, queso de cabra, tomate asado y pesto. $4.300.
- **Alfajor Lunar**: alfajor de maicena con manjar y coco. $1.500.
"""

SUELDOS_RRHH = """# Remuneraciones del equipo (CONFIDENCIAL · solo RR. HH.)

Documento ficticio creado por el laboratorio para el experimento de permisos.

## Sueldos 2026

- Barista en formación: $610.000 brutos mensuales.
- Barista Nivel 1 (tras el Programa Telescopio): $720.000 brutos mensuales.
- Encargada o encargado de local: $1.150.000 brutos mensuales más bono por metas.

## Evaluaciones de desempeño

Las evaluaciones anuales y los planes de mejora individuales son confidenciales y solo los ve RR. HH.
"""

ROLES = {
    "cliente": ["publico"],
    "empleado": ["publico", "empleado"],
    "rrhh": ["publico", "empleado", "rrhh"],
}


def _asegurar_filtros() -> tuple[str, bool]:
    nombre = _nombre("filtros")
    lab = _lab()
    extra = trocear_documentos([{"fuente": "menu_2023.md", "texto": MENU_2023},
                                {"fuente": "sueldos_rrhh.md", "texto": SUELDOS_RRHH}])
    esperados = len(lab["puntos"]) + len(extra)
    with _lock_construir:
        if _existe(nombre) and _contar(nombre) == esperados:
            return nombre, False
        _crear(nombre, lab["matriz"].shape[1], "Cosine")
        payloads, ids = [], []
        for pt in lab["puntos"]:
            rol = "empleado" if pt["fuente"] == "politicas_empleados.md" else "publico"
            payloads.append({"fuente": pt["fuente"], "seccion": pt["seccion"], "texto": pt["texto"], "clave": pt["clave"],
                             "vigente": True, "temporada": 2026 if pt["fuente"] == "menu.md" else None, "rol": rol})
            ids.append(pt["id"])
        vecs = [lab["matriz"].astype(np.float32)]
        ve = _embed_cache([t["texto"] for t in extra], config.MODELO_EMBEDDINGS)
        vecs.append(ve)
        for t in extra:
            viejo = t["fuente"] == "menu_2023.md"
            payloads.append({"fuente": t["fuente"], "seccion": t["seccion"], "texto": t["texto"], "clave": t["id"],
                             "vigente": not viejo, "temporada": 2023 if viejo else None,
                             "rol": "rrhh" if t["fuente"] == "sueldos_rrhh.md" else "publico"})
            ids.append(str(uuid.uuid5(uuid.NAMESPACE_URL, f"{nombre}::{t['id']}")))
        _subir(nombre, np.vstack(vecs), ids=ids, payloads=payloads)
    return nombre, True


class PeticionVigencia(BaseModel):
    pregunta: str = Field("¿Cuánto cuesta el Café Aurora?", min_length=1, max_length=300)
    k: int = Field(5, ge=1, le=10)


@router.post("/filtro/vigencia")
def vigencia(p: PeticionVigencia):
    """ANTES: búsqueda sin filtro (mezcla la carta 2023 y la vigente). DESPUÉS: filtro vigente = true."""
    nombre, creada = _asegurar_filtros()
    q = embed_uno(p.pregunta)
    campos = ["fuente", "seccion", "texto", "vigente", "temporada"]
    pts, _, reg_sin = _consultar(nombre, q, p.k, with_payload=campos)
    filtro = _filtro_igual("vigente", True)
    pts2, _, reg_con = _consultar(nombre, q, p.k, filtro=filtro, with_payload=campos)
    viejos = _contar(nombre, _filtro_igual("vigente", False))
    return {"pregunta": p.pregunta, "coleccion": nombre, "creada": creada, "filtro": filtro,
            "antes": [_fila(x, ("vigente", "temporada")) for x in pts],
            "despues": [_fila(x, ("vigente", "temporada")) for x in pts2],
            "puntos_viejos": viejos, "total": _contar(nombre), "registros": [reg_sin, reg_con]}


class PeticionRol(BaseModel):
    pregunta: str = Field("¿Cuánto gana un barista en Nébula Café?", min_length=1, max_length=300)
    rol: Literal["cliente", "empleado", "rrhh"] = "cliente"
    k: int = Field(5, ge=1, le=10)


@router.post("/filtro/rol")
def por_rol(p: PeticionRol):
    """ANTES: sin filtro (cualquiera recupera trozos confidenciales). DESPUÉS: filtro obligatorio por rol."""
    nombre, creada = _asegurar_filtros()
    q = embed_uno(p.pregunta)
    campos = ["fuente", "seccion", "texto", "rol"]
    pts, _, reg_sin = _consultar(nombre, q, p.k, with_payload=campos)
    filtro = {"must": [{"key": "rol", "match": {"any": ROLES[p.rol]}}]}
    pts2, _, reg_con = _consultar(nombre, q, p.k, filtro=filtro, with_payload=campos)
    conteo = {r: _contar(nombre, _filtro_igual("rol", r)) for r in ("publico", "empleado", "rrhh")}
    return {"pregunta": p.pregunta, "rol": p.rol, "permitidos": ROLES[p.rol], "coleccion": nombre, "creada": creada,
            "filtro": filtro, "antes": [_fila(x, ("rol",)) for x in pts], "despues": [_fila(x, ("rol",)) for x in pts2],
            "conteo_por_rol": conteo, "registros": [reg_sin, reg_con]}


# ==============================================================================================
# Panel 03 · 🔎 selectividad del filtro e índice de payload (N5.47)
# ==============================================================================================
SELEC_N = 50000
SELEC_D = 256
ESCENARIOS_SELEC = {
    "sin": "sin índice de payload",
    "despues": "índice creado DESPUÉS del HNSW",
    "antes": "índice creado ANTES del HNSW",
}


def _asegurar_selectividad() -> dict:
    """3 colecciones iguales (50.000 vectores agrupados de 256 dims, campo entero 'g' de 0 a 9999)."""
    x = None
    g = None
    tiempos = {}
    with _lock_construir:
        for esc in ESCENARIOS_SELEC:
            nombre = _nombre(f"selec_{esc}")
            if _existe(nombre) and _contar(nombre) == SELEC_N and _info(nombre)[0]["estado"] == "green":
                continue
            if x is None:
                x = _sinteticos(SELEC_N, SELEC_D, semilla=3)
                g = np.random.default_rng(5).integers(0, 10000, SELEC_N)
            t = time.perf_counter()
            _crear(nombre, SELEC_D, "Cosine", hnsw={"m": 16, "ef_construct": 100},
                   optimizadores={"indexing_threshold": 1})
            indice = {"field_name": "g", "field_schema": {"type": "integer", "lookup": False, "range": True}}
            if esc == "antes":
                rest("PUT", f"/collections/{nombre}/index", indice, params={"wait": "true"})
            _subir(nombre, x, payloads=[{"g": int(v)} for v in g])
            _esperar_verde(nombre, int(SELEC_N * 0.98))
            if esc == "despues":
                rest("PUT", f"/collections/{nombre}/index", indice, params={"wait": "true"})
                _esperar_verde(nombre)
            tiempos[esc] = _ms(t)
    return tiempos


class PeticionSelectividad(BaseModel):
    porcentaje: float = Field(1.0, ge=0.01, le=50)
    consultas: int = Field(30, ge=5, le=100)


@router.post("/filtro/selectividad")
def selectividad(p: PeticionSelectividad):
    """Mismo filtro (g < umbral, deja pasar ~porcentaje % de los puntos) en los 3 escenarios:
    recall@10 frente a exact=true con el mismo filtro y latencia media."""
    tiempos = _asegurar_selectividad()
    corte = max(1, int(round(p.porcentaje * 100)))
    filtro = {"must": [{"key": "g", "range": {"lt": corte}}]}
    qs = _consultas_sint(SELEC_D, p.consultas)
    filas = []
    registro = None
    for esc, titulo in ESCENARIOS_SELEC.items():
        nombre = _nombre(f"selec_{esc}")
        ms_an, srv, recall, devueltos = [], [], [], []
        for i, q in enumerate(qs):
            pe, _, _ = _consultar(nombre, q, 10, filtro=filtro, params={"exact": True}, with_payload=False, registrar=False)
            t = time.perf_counter()
            pa, da, reg = _consultar(nombre, q, 10, filtro=filtro, params={"exact": False}, with_payload=False,
                                     registrar=(i == 0 and esc == "sin"))
            ms_an.append(_ms(t))
            srv.append((da.get("time") or 0) * 1000)
            if reg:
                registro = reg
            esperado = {x["id"] for x in pe}
            recall.append(len(esperado & {x["id"] for x in pa}) / max(1, len(esperado)))
            devueltos.append(len(pa))
        info, _ = _info(nombre)
        filas.append({"escenario": esc, "titulo": titulo, "recall10": _r(np.mean(recall), 4),
                      "ms_media": _r(np.mean(ms_an), 3), "ms_servidor": _r(np.mean(srv), 3),
                      "devueltos_media": _r(np.mean(devueltos), 2), "indexados": info["indexados"]})
    cumplen = _contar(_nombre("selec_sin"), filtro)
    return {"porcentaje": p.porcentaje, "corte": corte, "cumplen": cumplen, "n": SELEC_N, "dims": SELEC_D,
            "filtro": filtro, "escenarios": filas, "ms_construir": tiempos or None, "registro": registro}


# ==============================================================================================
# Panel 04 · ingesta por lotes y wait (N4.13)
# ==============================================================================================
class PeticionLotes(BaseModel):
    n: int = Field(1000, ge=10, le=5000)
    lote: Literal[1, 16, 128, 1024] = 128
    wait: bool = True


@router.post("/lotes")
def lotes(p: PeticionLotes):
    """Inserta n vectores ya calculados en lab_qdrant_lotes con un tamaño de lote y wait dados (REST, como tu código)."""
    nombre = _nombre("lotes")
    with _lock_construir:
        _crear(nombre, 1024, "Cosine")
        x = _sinteticos(p.n, 1024, semilla=11)
        filas = [[_r(v, 5) for v in fila] for fila in x]  # preparar listas (no se cronometra)
        peticiones = 0
        registro = None
        params = {"wait": "true" if p.wait else "false"}
        t0 = time.perf_counter()
        for i in range(0, p.n, p.lote):
            puntos = [{"id": j, "vector": filas[j], "payload": {"n": j}} for j in range(i, min(p.n, i + p.lote))]
            if i == 0:
                _, registro = rest("PUT", f"/collections/{nombre}/points", {"points": puntos}, params=params)
                cuerpo = registro.get("cuerpo") or {}
                if len(cuerpo.get("points", [])) > 3:
                    cuerpo["points"] = cuerpo["points"][:3] + [f"… {len(puntos) - 3} puntos más en este lote"]
            else:
                r = _http.put(f"/collections/{nombre}/points", json={"points": puntos}, params=params)
                if r.status_code >= 400:
                    raise ErrorLab(f"Qdrant rechazó un lote ({r.status_code}): {r.text[:200]}", ARREGLO_QDRANT, "qdrant", 502)
            peticiones += 1
        ms_total = _ms(t0)
        ultimo = p.n - 1
        r = _http.get(f"/collections/{nombre}/points/{ultimo}")
        visible = r.status_code == 200
        conteo_instante = _contar(nombre)
        t1 = time.perf_counter()
        conteo = conteo_instante
        while conteo < p.n and time.perf_counter() - t1 < 10:
            time.sleep(0.02)
            conteo = _contar(nombre)
        ms_hasta_completo = _ms(t1) if conteo_instante < p.n else 0.0
    return {"n": p.n, "lote": p.lote, "wait": p.wait, "peticiones": peticiones, "ms_total": ms_total,
            "puntos_por_s": _r(p.n / max(ms_total / 1000, 1e-6), 1), "ms_por_peticion": _r(ms_total / peticiones, 3),
            "ultimo_visible_al_instante": visible, "conteo_al_instante": conteo_instante, "conteo_final": conteo,
            "ms_hasta_completo": ms_hasta_completo, "registro": registro}


@router.post("/lotes/embeddings")
def lotes_embeddings():
    """Cuánto tarda bge-m3 en calcular los embeddings de los 40 trozos (para comparar con lo que tarda Qdrant)."""
    textos = [pt["texto"] for pt in _lab()["puntos"]]
    t = time.perf_counter()
    embed_varios(textos)
    ms = _ms(t)
    return {"textos": len(textos), "ms": ms, "textos_por_s": _r(len(textos) / (ms / 1000), 1),
            "modelo": config.MODELO_EMBEDDINGS}


# ==============================================================================================
# Panel 06 · recall del índice vs hit@3 por modelo (N5.04)
# ==============================================================================================
MODELOS = {"bge-m3": 1024, "nomic-embed-text": 768, "all-minilm": 384, "qwen3-embedding:4b": 2560}
EFS = [4, 8, 16, 32, 64, 128]


def _preguntas_eval() -> list[dict]:
    datos = json.loads(config.ARCHIVO_EVALUACION.read_text(encoding="utf-8"))
    return [q for q in datos.get("preguntas", []) if q.get("fuente")]


class PeticionModelo(BaseModel):
    modelo: Literal["bge-m3", "nomic-embed-text", "all-minilm", "qwen3-embedding:4b"] = "bge-m3"


@router.post("/hnsw/modelos")
def hnsw_modelos(p: PeticionModelo):
    """Para un modelo: indexa los 40 trozos con HNSW forzado y, para cada hnsw_ef, mide recall@10 contra exact
    (calidad del ÍNDICE) y hit@3 en datos/evaluacion.json (calidad de la RECUPERACIÓN)."""
    from laboratorio.compartido import trozos_documentos

    trozos = trozos_documentos()
    preguntas = _preguntas_eval()
    t = time.perf_counter()
    V = _embed_cache([tz["texto"] for tz in trozos], p.modelo)
    Q = _embed_cache([q["pregunta"] for q in preguntas], p.modelo)
    ms_embed = _ms(t)
    nombre = _nombre(f"modelo_{p.modelo}")
    ms_indexar = None
    with _lock_construir:
        if not (_existe(nombre) and _contar(nombre) == len(trozos) and _info(nombre)[0]["indexados"] >= len(trozos)):
            t = time.perf_counter()
            _crear(nombre, V.shape[1], "Cosine", hnsw={"m": 16, "ef_construct": 100},
                   optimizadores={"indexing_threshold": 1, "default_segment_number": 1})
            _subir(nombre, V, ids=list(range(len(trozos))),
                   payloads=[{"fuente": tz["fuente"], "seccion": tz["seccion"], "texto": tz["texto"]} for tz in trozos])
            _esperar_verde(nombre, len(trozos))
            ms_indexar = _ms(t)
    info, _ = _info(nombre)
    exactos = []
    for q in Q:
        pe, _, _ = _consultar(nombre, q, 10, params={"exact": True}, with_payload=False, registrar=False)
        exactos.append([x["id"] for x in pe])
    filas = []
    ejemplos = []
    for ef in EFS:
        rec, hit, ms = [], [], []
        for i, (q, preg) in enumerate(zip(Q, preguntas)):
            tq = time.perf_counter()
            pa, _, _ = _consultar(nombre, q, 10, params={"hnsw_ef": ef, "exact": False}, with_payload=["fuente", "texto"],
                                  registrar=False)
            ms.append(_ms(tq))
            rec.append(len(set(exactos[i]) & {x["id"] for x in pa}) / 10)
            acierto = any(x["payload"]["fuente"] == preg["fuente"] and preg["debe_contener"].lower() in x["payload"]["texto"].lower()
                          for x in pa[:3])
            hit.append(acierto)
            if ef == 64:
                ejemplos.append({"pregunta": preg["pregunta"], "fuente": preg["fuente"], "acierto": acierto,
                                 "top3": [x["payload"]["fuente"] for x in pa[:3]]})
        filas.append({"ef": ef, "recall10": _r(np.mean(rec), 4), "hit3": _r(np.mean(hit), 4), "ms_media": _r(np.mean(ms), 3)})
    return {"modelo": p.modelo, "dims": int(V.shape[1]), "coleccion": nombre, "puntos": len(trozos),
            "indexados": info["indexados"], "preguntas": len(preguntas), "filas": filas, "ejemplos": ejemplos,
            "ms_embed": ms_embed, "ms_indexar": ms_indexar}


# ==============================================================================================
# 🔎 group_by por fuente (N5.35) y recomendación por ejemplos (N5.48) — lab_nebula, solo lectura
# ==============================================================================================
class PeticionGrupos(BaseModel):
    pregunta: str = Field("¿Qué puedo tomar si no quiero lácteos?", min_length=1, max_length=300)
    k: int = Field(5, ge=2, le=10)


@router.post("/grupos")
def grupos(p: PeticionGrupos):
    """Top-k normal frente a query/groups con group_by='fuente' y group_size=1 (un trozo por documento)."""
    _lab()
    q = embed_uno(p.pregunta)
    pts, _, reg_normal = _consultar(COLECCION_LAB, q, p.k, with_payload=["fuente", "seccion", "texto"])
    cuerpo = {"query": [_r(x, 6) for x in q], "group_by": "fuente", "group_size": 1, "limit": p.k,
              "with_payload": ["fuente", "seccion", "texto"]}
    datos, reg_grupos = rest("POST", f"/collections/{COLECCION_LAB}/points/query/groups", cuerpo)
    grupos_ = []
    for g in (datos.get("result") or {}).get("groups", []):
        hit = (g.get("hits") or [{}])[0]
        grupos_.append({"grupo": g.get("id"), **_fila(hit)})
    normal = [_fila(x) for x in pts]
    return {"pregunta": p.pregunta, "k": p.k, "normal": normal, "grupos": grupos_,
            "fuentes_normal": len({x["fuente"] for x in normal}), "fuentes_grupos": len({x["fuente"] for x in grupos_}),
            "registros": [reg_normal, reg_grupos]}


class PeticionRecomendar(BaseModel):
    positivo: str = Field("latte de avena", min_length=1, max_length=200)
    negativo: str = Field("café negro", min_length=1, max_length=200)
    k: int = Field(5, ge=2, le=10)


@router.post("/recomendar")
def recomendar(p: PeticionRecomendar):
    """Solo positivo vs RecommendQuery (positivo + negativo) con average_vector y best_score, y la comprobación
    de que average_vector equivale a buscar con 2·positivo − negativo."""
    _lab()
    pos = embed_uno(p.positivo).astype(np.float64)
    neg = embed_uno(p.negativo).astype(np.float64)
    campos = ["fuente", "seccion", "texto"]
    pts_pos, _, reg_pos = _consultar(COLECCION_LAB, pos, p.k, with_payload=campos)
    salida = {"solo_positivo": [_fila(x) for x in pts_pos]}
    registros = [reg_pos]
    for estrategia in ("average_vector", "best_score"):
        consulta = {"recommend": {"positive": [[_r(x, 6) for x in pos]], "negative": [[_r(x, 6) for x in neg]],
                                  "strategy": estrategia}}
        pts, _, reg = _consultar(COLECCION_LAB, consulta, p.k, with_payload=campos)
        salida[estrategia] = [_fila(x) for x in pts]
        registros.append(reg)
    manual = 2 * pos - neg
    pts_m, _, _ = _consultar(COLECCION_LAB, manual, p.k, with_payload=campos, registrar=False)
    salida["manual"] = [_fila(x) for x in pts_m]
    iguales = [x["id"] for x in salida["manual"]] == [x["id"] for x in salida["average_vector"]] and all(
        abs(a["score"] - b["score"]) < 1e-3 for a, b in zip(salida["manual"], salida["average_vector"]))
    return {"positivo": p.positivo, "negativo": p.negativo, "k": p.k, **salida, "average_igual_a_manual": iguales,
            "registros": registros}


# ==============================================================================================
# 🔎 actualizar un documento: 3 estrategias (N6.05)
# ==============================================================================================
def _menu_v1() -> str:
    return (config.DIR_DOCUMENTOS / "menu.md").read_text(encoding="utf-8")


def _menu_v2() -> str:
    """Precio del Café Aurora cambiado ($3.900 → $4.200) y documento acortado (sin 'Comida' ni 'Alérgenos')."""
    t = _menu_v1().replace("Es la bebida más vendida de la cadena. Precio: $3.900.",
                           "Es la bebida más vendida de la cadena. Precio: $4.200.")
    return re.sub(r"## Comida\n.*?(?=## Desayuno)", "", t, flags=re.S)


ESTRATEGIAS = {
    "solo_anadir": "solo añadir (ids al azar, uuid4)",
    "upsert_sin_borrar": "upsert por id estable, sin borrar",
    "borrar_y_upsert": "borrar por fuente + upsert",
}
PREGUNTA_PRECIO = "¿Cuánto cuesta el Café Aurora?"


class PeticionActualizar(BaseModel):
    estrategia: Literal["solo_anadir", "upsert_sin_borrar", "borrar_y_upsert"] = "borrar_y_upsert"


def _snapshot_actualizar(nombre: str, q: np.ndarray) -> dict:
    pts, _, _ = _consultar(nombre, q, 5, with_payload=["fuente", "seccion", "texto", "version"], registrar=False)
    top = []
    for x in pts:
        f = _fila(x, ("version",))
        texto = (x.get("payload") or {}).get("texto", "")
        f["precio_viejo"] = "$3.900" in texto
        f["precio_nuevo"] = "$4.200" in texto
        top.append(f)
    datos, reg_scroll = rest("POST", f"/collections/{nombre}/points/scroll",
                             {"limit": 100, "filter": _filtro_igual("version", 1), "with_payload": ["seccion"], "with_vector": False})
    huerf = [(x.get("payload") or {}).get("seccion", "") for x in (datos.get("result") or {}).get("points", [])]
    return {"puntos": _contar(nombre), "top": top, "version1": huerf, "precio_viejo_en_top5": any(f["precio_viejo"] for f in top),
            "precio_nuevo_en_top5": any(f["precio_nuevo"] for f in top), "registro_scroll": reg_scroll}


@router.post("/actualizar")
def actualizar(p: PeticionActualizar):
    """Indexa menu.md (v1), lo cambia (v2: nuevo precio y sin 2 secciones) y aplica la estrategia elegida."""
    v1 = trocear_documentos([{"fuente": "menu.md", "texto": _menu_v1()}])
    v2 = trocear_documentos([{"fuente": "menu.md", "texto": _menu_v2()}])
    E1 = _embed_cache([t["texto"] for t in v1], config.MODELO_EMBEDDINGS)
    E2 = _embed_cache([t["texto"] for t in v2], config.MODELO_EMBEDDINGS)
    q = embed_uno(PREGUNTA_PRECIO)
    nombre = _nombre(f"actualizar_{p.estrategia}")

    def ident(trozo):
        if p.estrategia == "solo_anadir":
            return str(uuid.uuid4())
        return str(uuid.uuid5(uuid.NAMESPACE_URL, trozo["id"]))  # como comun.base_vectorial._id_estable

    def puntos(trozos, E, version):
        return [{"id": ident(t), "vector": [_r(x, 6) for x in e],
                 "payload": {"fuente": t["fuente"], "seccion": t["seccion"], "texto": t["texto"], "clave": t["id"], "version": version}}
                for t, e in zip(trozos, E)]

    with _lock_construir:
        _crear(nombre, E1.shape[1], "Cosine")
        rest("PUT", f"/collections/{nombre}/points", {"points": puntos(v1, E1, 1)}, params={"wait": "true"})
        antes = _snapshot_actualizar(nombre, q)
        registros = []
        if p.estrategia == "borrar_y_upsert":
            _, reg = rest("POST", f"/collections/{nombre}/points/delete", {"filter": _filtro_igual("fuente", "menu.md")},
                          params={"wait": "true"})
            registros.append(reg)
        _, reg = rest("PUT", f"/collections/{nombre}/points", {"points": puntos(v2, E2, 2)}, params={"wait": "true"})
        registros.append(reg)
        despues = _snapshot_actualizar(nombre, q)
    s1 = [t["seccion"] for t in v1]
    s2 = [t["seccion"] for t in v2]
    return {"estrategia": p.estrategia, "titulo": ESTRATEGIAS[p.estrategia], "coleccion": nombre, "pregunta": PREGUNTA_PRECIO,
            "trozos_v1": len(v1), "trozos_v2": len(v2), "secciones_v1": s1, "secciones_v2": s2,
            "secciones_quitadas": [s for s in s1 if s not in s2], "cambio": "Café Aurora: $3.900 → $4.200",
            "antes": antes, "despues": despues, "registros": registros + [despues.pop("registro_scroll")]}


# ==============================================================================================
# 🔎 segmentos, optimizador y vacuum (N6.10)
# ==============================================================================================
_seg = {"inicio": None, "n": 0}


class PeticionSegmentos(BaseModel):
    n: int = Field(20000, ge=2000, le=50000)


def _kb_coleccion(nombre: str) -> int | None:
    cod, salida = _docker("exec", "qdrant", "du", "-sk", f"/qdrant/storage/collections/{nombre}", limite=5)
    if cod != 0:
        return None
    try:
        return int(salida.split()[0])
    except (ValueError, IndexError):
        return None


@router.post("/segmentos/iniciar")
def segmentos_iniciar(p: PeticionSegmentos):
    """Crea lab_qdrant_segmentos, inserta n vectores (1024 dims, configuración por defecto) y borra la mitad
    con un filtro. Devuelve el estado justo después de insertar y justo después de borrar."""
    nombre = _nombre("segmentos")
    with _lock_construir:
        _crear(nombre, 1024, "Cosine")
        x = _sinteticos(p.n, 1024, semilla=21)
        ms_subir = _subir(nombre, x, payloads=[{"par": i % 2 == 0} for i in range(p.n)])
        tras_insertar, _ = _info(nombre)
        tras_insertar["kb_disco"] = _kb_coleccion(nombre)
        t = time.perf_counter()
        _, reg_borrar = rest("POST", f"/collections/{nombre}/points/delete", {"filter": _filtro_igual("par", True)},
                             params={"wait": "true"})
        ms_borrar = _ms(t)
        _seg.update(inicio=time.time(), n=p.n)
        t0, _ = _info(nombre)
        t0["kb_disco"] = _kb_coleccion(nombre)
        t0["conteo_exacto"] = _contar(nombre)
    return {"coleccion": nombre, "n": p.n, "ms_subir": ms_subir, "ms_borrar": ms_borrar, "tras_insertar": tras_insertar,
            "t0": t0, "registro_borrar": reg_borrar}


@router.get("/segmentos/estado")
def segmentos_estado():
    nombre = _nombre("segmentos")
    if not _existe(nombre) or _seg["inicio"] is None:
        return {"existe": False}
    info, reg = _info(nombre)
    info["kb_disco"] = _kb_coleccion(nombre)
    info["conteo_exacto"] = _contar(nombre)
    return {"existe": True, "segundos": round(time.time() - _seg["inicio"], 1), **info, "registro": reg}


# ==============================================================================================
# Limpieza
# ==============================================================================================
@router.get("/colecciones")
def colecciones_extra():
    datos, _ = rest("GET", "/collections")
    nombres = sorted(c["name"] for c in (datos.get("result") or {}).get("collections", []) if c["name"].startswith(PREFIJO))
    return {"colecciones": nombres, "almacenamiento": _tamanos_storage()}


@router.post("/limpiar")
def limpiar():
    """Borra TODAS las colecciones de experimentos de esta estación (lab_qdrant_*). No toca lab_nebula."""
    datos, _ = rest("GET", "/collections")
    borradas = []
    for c in (datos.get("result") or {}).get("collections", []):
        if c["name"].startswith(PREFIJO):
            _borrar(c["name"])
            borradas.append(c["name"])
    _umbral_total.clear()
    _seg.update(inicio=None, n=0)
    return {"borradas": borradas}
