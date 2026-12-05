"""Endpoints de la estación #mapa (EL MAPA DEL SIGNIFICADO).

- GET  /api/mapa/ejes         qué separa cada eje del PCA, varianza explicada y composición de cada cuadrante
- GET  /api/mapa/sugerencias  preguntas de datos/evaluacion.json para el buscador
- POST /api/mapa/comparar     vectorial vs BM25 vs híbrida (RRF) con la cuenta de RRF visible

La búsqueda en sí usa los endpoints comunes (/api/buscar, /api/coleccion/puntos). /api/mapa/comparar
reproduce EXACTAMENTE la lógica de /api/buscar (y de comun.buscar_hibrido): top-20 de cada método,
fusionados con comun.fusion_rrf (constante 60), pero devuelve además las posiciones y los aportes
1/(60+posición) de cada lista para poder enseñar la cuenta.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from comun import config
from comun.base_vectorial import fusion_rrf
from comun.texto import tokenizar

from laboratorio.compartido import ErrorLab, embed_uno, proyectar_vector, puntos_coleccion

router = APIRouter(prefix="/mapa", tags=["mapa"])

CONSTANTE_RRF = 60
CANDIDATOS_HIBRIDO = 20  # igual que comun.buscar_hibrido y /api/buscar

# Palabras vacías (para explicar los ejes con palabras con contenido; BM25 sí las usa todas).
VACIAS = set("""
a al algo algun alguna algunas alguno algunos ante antes asi aun bajo bien cada como con contra cual cuales cuando de del
desde donde dos durante e el ella ellas ello ellos en entre era eres es esa esas ese eso esos esta estan estas este esto
estos fue fueron ha hace hacen hacer han hasta hay la las le les lo los mas me mi mis mucho muy nada ni no nos o os otra
otras otro otros para pero poco por porque que quien se sea segun ser si sin sobre solo son su sus tambien tan te tiene
tienen todo todos tu tus un una uno unos usted y ya cuanto cuanta cuantos cuantas puede pueden debe deben cualquier
cuenta toda todas mismo misma vez veces dia dias ano anos the of
""".split())

_cache: dict = {}


def _r(x: float, n: int = 6) -> float:
    return round(float(x), n)


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 1)


def _bm25(datos: dict):
    """Índice BM25 de los trozos de lab_nebula (cacheado mientras no cambie la colección)."""
    from rank_bm25 import BM25Okapi

    if _cache.get("bm25_de") is not datos:
        _cache["bm25"] = BM25Okapi([tokenizar(p["texto"]) for p in datos["puntos"]])
        _cache["bm25_de"] = datos
    return _cache["bm25"]


# ----------------------------------------------------------------------------------------------
# Ejes y cuadrantes
# ----------------------------------------------------------------------------------------------
def _palabras_eje(tokens_por_trozo: list[set], coord: np.ndarray, n: int = 7) -> dict:
    """Palabras cuya presencia se asocia con un extremo del eje (correlación punto-biserial)."""
    total = len(tokens_por_trozo)
    df: dict[str, int] = {}
    for toks in tokens_por_trozo:
        for t in toks:
            df[t] = df.get(t, 0) + 1
    std = float(np.std(coord)) or 1.0
    puntuadas = []
    for palabra, f in df.items():
        if f < 2 or f > total * 0.6 or palabra in VACIAS or len(palabra) < 3 or palabra.isdigit():
            continue
        con = np.array([palabra in toks for toks in tokens_por_trozo])
        p = con.mean()
        r = (coord[con].mean() - coord[~con].mean()) * math.sqrt(p * (1 - p)) / std
        puntuadas.append((r, palabra, f, float(coord[con].mean())))
    puntuadas.sort()
    negativas = [{"palabra": w, "r": _r(r, 3), "trozos": f, "media": _r(m, 4)} for r, w, f, m in puntuadas[:n] if r < 0]
    positivas = [{"palabra": w, "r": _r(r, 3), "trozos": f, "media": _r(m, 4)} for r, w, f, m in reversed(puntuadas[-n:]) if r > 0]
    return {"negativo": negativas, "positivo": positivas}


def _cuadrante(x: float, y: float) -> str:
    if x >= 0 and y >= 0:
        return "I"
    if x < 0 and y >= 0:
        return "II"
    if x < 0:
        return "III"
    return "IV"


@router.get("/ejes")
def ejes():
    """Qué separa cada eje del mapa (fuentes, palabras y trozos en cada extremo), cuánta información
    conserva cada eje (varianza explicada) y qué hay en cada cuadrante."""
    t = time.perf_counter()
    datos = puntos_coleccion()
    if _cache.get("ejes_de") is datos:
        return {**_cache["ejes"], "ms": _ms(t), "cacheado": True}

    puntos, matriz, xy, fuentes = datos["puntos"], datos["matriz"], datos["xy"], datos["fuentes"]
    n = len(puntos)
    if n < 3:
        raise ErrorLab("Hay muy pocos trozos para analizar los ejes.", "Prepara los datos en el Panel de control.", "qdrant", 409)

    # Varianza de TODOS los componentes (el mapa solo usa los 2 primeros).
    centrada = matriz - matriz.mean(axis=0)
    s = np.linalg.svd(centrada, compute_uv=False)
    var = (s**2) / np.sum(s**2)
    primeros = [_r(v, 4) for v in var[:10]]

    tokens = [set(tokenizar(p["texto"])) for p in puntos]
    salida_ejes = []
    for e in range(2):
        coord = xy[:, e]
        por_fuente = []
        for i_f, f in enumerate(fuentes):
            idx = [i for i, p in enumerate(puntos) if p["fuente"] == f]
            por_fuente.append({"fuente": f, "fuente_indice": i_f, "media": _r(coord[idx].mean(), 4), "n": len(idx)})
        por_fuente.sort(key=lambda d: d["media"])
        orden = np.argsort(coord)
        extremo = lambda ids: [  # noqa: E731
            {"id": puntos[i]["id"], "fuente": puntos[i]["fuente"], "fuente_indice": fuentes.index(puntos[i]["fuente"]),
             "seccion": puntos[i]["seccion"], "valor": _r(coord[i], 4)} for i in ids
        ]
        salida_ejes.append({
            "eje": e + 1,
            "varianza": _r(var[e], 4),
            "rango": [_r(coord.min(), 4), _r(coord.max(), 4)],
            "por_fuente": por_fuente,
            "trozos_negativos": extremo(orden[:3]),
            "trozos_positivos": extremo(orden[::-1][:3]),
            "palabras": _palabras_eje(tokens, coord),
            "lado_negativo": por_fuente[0]["fuente"],
            "lado_positivo": por_fuente[-1]["fuente"],
        })

    cuadrantes = []
    for nombre, signo in (("I", "x+ y+"), ("II", "x− y+"), ("III", "x− y−"), ("IV", "x+ y−")):
        idx = [i for i in range(n) if _cuadrante(xy[i, 0], xy[i, 1]) == nombre]
        conteo = {f: 0 for f in fuentes}
        for i in idx:
            conteo[puntos[i]["fuente"]] += 1
        dominante = max(conteo, key=conteo.get) if idx else None
        cuadrantes.append({
            "cuadrante": nombre, "signos": signo, "n": len(idx),
            "por_fuente": [{"fuente": f, "fuente_indice": fuentes.index(f), "n": c} for f, c in conteo.items() if c],
            "dominante": dominante,
            "fraccion_dominante": _r(conteo[dominante] / len(idx), 3) if idx else 0,
            "secciones": [puntos[i]["seccion"] for i in idx][:12],
        })

    resultado = {
        "n": n,
        "dimensiones": int(matriz.shape[1]),
        "varianza_explicada": [_r(var[0], 4), _r(var[1], 4)],
        "varianza_mapa": _r(var[0] + var[1], 4),
        "varianza_resto": _r(1 - var[0] - var[1], 4),
        "varianza_componentes": primeros,
        "componentes_con_informacion": int(np.sum(var > 1e-9)),
        "componentes_para_80": int(np.searchsorted(np.cumsum(var), 0.8) + 1),
        "ejes": salida_ejes,
        "cuadrantes": cuadrantes,
    }
    _cache["ejes"] = resultado
    _cache["ejes_de"] = datos
    return {**resultado, "ms": _ms(t), "cacheado": False}


# ----------------------------------------------------------------------------------------------
# Sugerencias para el buscador
# ----------------------------------------------------------------------------------------------
@router.get("/sugerencias")
def sugerencias():
    """Preguntas de datos/evaluacion.json (con su fuente correcta) para sugerir en el buscador."""
    try:
        datos = json.loads(config.ARCHIVO_EVALUACION.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"preguntas": [], "aviso": "No pude leer datos/evaluacion.json."}
    preguntas = [
        {"id": p.get("id"), "pregunta": p.get("pregunta"), "fuente": p.get("fuente"),
         "fuera_de_dominio": bool(p.get("fuera_de_dominio")), "debe_contener": p.get("debe_contener")}
        for p in datos.get("preguntas", []) if p.get("pregunta")
    ]
    return {"preguntas": preguntas, "n": len(preguntas)}


# ----------------------------------------------------------------------------------------------
# Vectorial vs BM25 vs híbrida (RRF) con la cuenta visible
# ----------------------------------------------------------------------------------------------
class PeticionComparar(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(8, ge=1, le=40)


@router.post("/comparar")
def comparar(p: PeticionComparar):
    """Los tres rankings de la misma pregunta + posiciones, aportes RRF y palabras coincidentes de cada trozo."""
    datos = puntos_coleccion()
    puntos, matriz = datos["puntos"], datos["matriz"]
    fuentes = datos["fuentes"]
    n = len(puntos)
    k = min(p.k, n)

    t = time.perf_counter()
    q = embed_uno(p.pregunta)
    ms_embed = _ms(t)

    # 1) vectorial: coseno con todos (igual que /api/buscar)
    t = time.perf_counter()
    normas = np.linalg.norm(matriz, axis=1) * np.linalg.norm(q)
    sims = (matriz @ q) / np.where(normas == 0, 1, normas)
    orden_v = [int(i) for i in np.argsort(-sims)]
    ms_vectorial = _ms(t)

    # 2) BM25 (palabras clave) con comun.tokenizar
    t = time.perf_counter()
    tokens_q = tokenizar(p.pregunta)
    bm25 = _bm25(datos)
    bm = np.asarray(bm25.get_scores(tokens_q), dtype=np.float64)
    orden_b = [int(i) for i in np.argsort(-bm, kind="stable")]
    ms_bm25 = _ms(t)

    # 3) híbrida: top-20 de cada lista fusionados con RRF (comun.fusion_rrf)
    t = time.perf_counter()
    lista_v = [{"id": puntos[i]["id"]} for i in orden_v[:CANDIDATOS_HIBRIDO]]
    lista_b = [{"id": puntos[i]["id"]} for i in orden_b[:CANDIDATOS_HIBRIDO]]
    fusion = {f["id"]: f["score"] for f in fusion_rrf([lista_v, lista_b], k=n, constante=CONSTANTE_RRF)}
    hib = np.array([fusion.get(pt["id"], 0.0) for pt in puntos])
    orden_h = [int(i) for i in np.argsort(-hib, kind="stable")]
    ms_hibrido = _ms(t)

    pos_v = {i: r for r, i in enumerate(orden_v, start=1)}
    pos_b = {i: r for r, i in enumerate(orden_b, start=1)}
    pos_h = {i: r for r, i in enumerate(orden_h, start=1)}
    idf = getattr(bm25, "idf", {})
    set_q = set(tokens_q)

    trozos = []
    for i, pt in enumerate(puntos):
        en_v = pos_v[i] <= CANDIDATOS_HIBRIDO
        en_b = pos_b[i] <= CANDIDATOS_HIBRIDO
        aporte_v = 1.0 / (CONSTANTE_RRF + pos_v[i]) if en_v else 0.0
        aporte_b = 1.0 / (CONSTANTE_RRF + pos_b[i]) if en_b else 0.0
        trozos.append({
            "id": pt["id"], "clave": pt["clave"], "fuente": pt["fuente"], "fuente_indice": fuentes.index(pt["fuente"]),
            "seccion": pt["seccion"], "texto": pt["texto"],
            "score_vectorial": _r(sims[i]), "rango_vectorial": pos_v[i],
            "score_bm25": _r(bm[i], 4), "rango_bm25": pos_b[i],
            "en_top_vectorial": en_v, "en_top_bm25": en_b,
            "aporte_vectorial": _r(aporte_v, 6), "aporte_bm25": _r(aporte_b, 6),
            "score_hibrido": _r(hib[i], 6), "rango_hibrido": pos_h[i],
            "coincidencias": sorted(set_q & set(tokenizar(pt["texto"]))),
        })

    def top(orden):
        return [puntos[i]["id"] for i in orden[:k]]

    return {
        "pregunta": p.pregunta,
        "k": k,
        "n": n,
        "constante_rrf": CONSTANTE_RRF,
        "candidatos": CANDIDATOS_HIBRIDO,
        "palabras_pregunta": [{"palabra": w, "idf": _r(idf.get(w, 0.0), 3), "en_trozos": int(sum(w in set(tokenizar(pt["texto"])) for pt in puntos))}
                              for w in dict.fromkeys(tokens_q)],
        "consulta_xy": proyectar_vector(q),
        "top": {"vectorial": top(orden_v), "bm25": top(orden_b), "hibrido": top(orden_h)},
        "bm25_sin_coincidencias": bool(np.max(bm) <= 0) if n else True,
        "trozos": trozos,
        "tiempos": {"ms_embed": ms_embed, "ms_vectorial": ms_vectorial, "ms_bm25": ms_bm25, "ms_hibrido": ms_hibrido},
    }
