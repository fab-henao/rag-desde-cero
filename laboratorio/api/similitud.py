"""Endpoints de la estación ¿Qué tan parecidos son? (#similitud).

Todo se calcula con numpy a partir de los embeddings reales de bge-m3, con la misma fórmula que el alumno
ve en pantalla: cos(θ) = (A·B) / (|A|·|B|).

    POST /api/similitud/comparar  {a, b, incluir_vectores}  → vectores, productos, producto punto, normas, coseno, distancia
    POST /api/similitud/pares     {pares: [{a, b}, ...]}     → coseno y distancia de cada pareja (para los experimentos)
    POST /api/similitud/matriz    {textos: [...]}            → matriz de cosenos de todos contra todos

Ampliación (experimentos de polisemia, límites, búsqueda, métricas y caché semántica):

    POST /api/similitud/cruce           {filas, columnas, modelos}  → coseno de cada fila con cada columna, por modelo
    POST /api/similitud/pares_modelos   {pares, modelos}            → coseno de cada pareja, por modelo
    POST /api/similitud/busqueda        {textos, consulta}          → matriz, consulta, 4 métricas normalizadas y sin normalizar
    POST /api/similitud/bucle_vs_matriz {n}                         → ms de un bucle de Python frente a numpy (M @ q)
    POST /api/similitud/anisotropia     {modelos}                   → histograma de cosenos entre los 40 trozos vs vectores al azar
(La caché semántica usa /pares: solo necesita cosenos de bge-m3.)
"""
from __future__ import annotations

import math
import time

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from comun import config
from laboratorio.compartido import ErrorLab, cliente_ollama, con_ollama, embed_varios, trozos_documentos

router = APIRouter(prefix="/similitud", tags=["similitud"])


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 1)


def _r(x: float, n: int = 6) -> float:
    return round(float(x), n)


def _limpiar(textos: list[str]) -> list[str]:
    limpios = [t.strip() for t in textos]
    if any(not t for t in limpios):
        raise ErrorLab("Hay una frase vacía. Escribe algo en cada casilla.", "Rellena todas las frases y vuelve a probar.", "", 400)
    return limpios


def _metricas(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    punto = float(a @ b)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    coseno = punto / (na * nb) if na and nb else 0.0
    coseno = max(-1.0, min(1.0, coseno))
    return {
        "producto_punto": _r(punto),
        "norma_a": _r(na),
        "norma_b": _r(nb),
        "coseno": _r(coseno),
        "angulo_grados": _r(math.degrees(math.acos(coseno)), 3),
        "distancia_euclidiana": _r(float(np.linalg.norm(a - b))),
    }


# ----------------------------------------------------------------------------------------------
class PeticionComparar(BaseModel):
    a: str = Field(..., min_length=1, max_length=2000)
    b: str = Field(..., min_length=1, max_length=2000)
    incluir_vectores: bool = True


@router.post("/comparar")
def comparar(p: PeticionComparar):
    """Compara dos frases: vectores reales, producto elemento a elemento y todas las cifras de la fórmula."""
    a_txt, b_txt = _limpiar([p.a, p.b])
    t = time.perf_counter()
    m = embed_varios([a_txt, b_txt]).astype(np.float64)
    ms_embed = _ms(t)
    a, b = m[0], m[1]
    productos = a * b
    resultado = {
        "a": a_txt,
        "b": b_txt,
        "dimensiones": int(a.shape[0]),
        **_metricas(a, b),
        "suma_positiva": _r(float(productos[productos > 0].sum())),
        "suma_negativa": _r(float(productos[productos < 0].sum())),
        "dims_positivas": int((productos > 0).sum()),
        "dims_negativas": int((productos < 0).sum()),
        "ms_embed": ms_embed,
        "modelo": config.MODELO_EMBEDDINGS,
    }
    orden = np.argsort(-productos)
    resultado["mas_suman"] = [{"dim": int(i), "a": _r(a[i]), "b": _r(b[i]), "producto": _r(productos[i], 8)} for i in orden[:8]]
    resultado["mas_restan"] = [{"dim": int(i), "a": _r(a[i]), "b": _r(b[i]), "producto": _r(productos[i], 8)}
                               for i in orden[::-1][:8]]
    if p.incluir_vectores:
        resultado["vector_a"] = [_r(x) for x in a]
        resultado["vector_b"] = [_r(x) for x in b]
    return resultado


# ----------------------------------------------------------------------------------------------
class Pareja(BaseModel):
    a: str = Field(..., min_length=1, max_length=2000)
    b: str = Field(..., min_length=1, max_length=2000)


class PeticionPares(BaseModel):
    pares: list[Pareja] = Field(..., min_length=1, max_length=40)


@router.post("/pares")
def pares(p: PeticionPares):
    """Coseno y distancia de varias parejas de frases (una sola llamada a bge-m3 para todas)."""
    textos = _limpiar([x for par in p.pares for x in (par.a, par.b)])
    unicos = list(dict.fromkeys(textos))
    t = time.perf_counter()
    m = embed_varios(unicos).astype(np.float64)
    ms = _ms(t)
    pos = {txt: i for i, txt in enumerate(unicos)}
    salida = []
    for par in p.pares:
        a, b = par.a.strip(), par.b.strip()
        salida.append({"a": a, "b": b, **_metricas(m[pos[a]], m[pos[b]])})
    return {"pares": salida, "ms_embed": ms, "modelo": config.MODELO_EMBEDDINGS}


# ----------------------------------------------------------------------------------------------
class PeticionMatriz(BaseModel):
    textos: list[str] = Field(..., min_length=2, max_length=12)


@router.post("/matriz")
def matriz(p: PeticionMatriz):
    """Matriz de similitud coseno de todos contra todos (y la pareja más y menos parecida)."""
    textos = _limpiar(p.textos)
    t = time.perf_counter()
    m = embed_varios(textos).astype(np.float64)
    ms = _ms(t)
    normas = np.linalg.norm(m, axis=1, keepdims=True)
    u = m / np.where(normas == 0, 1, normas)
    cosenos = np.clip(u @ u.T, -1.0, 1.0)
    n = len(textos)
    parejas = [(i, j, float(cosenos[i, j])) for i in range(n) for j in range(i + 1, n)]
    mas = max(parejas, key=lambda x: x[2])
    menos = min(parejas, key=lambda x: x[2])
    fuera = [x[2] for x in parejas]
    return {
        "textos": textos,
        "matriz": [[_r(x, 4) for x in fila] for fila in cosenos],
        "mas_parecida": {"i": mas[0], "j": mas[1], "coseno": _r(mas[2], 4)},
        "menos_parecida": {"i": menos[0], "j": menos[1], "coseno": _r(menos[2], 4)},
        "min_fuera_diagonal": _r(min(fuera), 4),
        "max_fuera_diagonal": _r(max(fuera), 4),
        "ms_embed": ms,
        "modelo": config.MODELO_EMBEDDINGS,
    }


# ==============================================================================================
# Ampliación
# ==============================================================================================
MODELOS_PERMITIDOS = ["bge-m3", "nomic-embed-text", "all-minilm", "qwen3-embedding:4b"]


def _embed_modelo(textos: list[str], modelo: str) -> np.ndarray:
    """Embeddings con cualquier modelo permitido (comun.llm.embed → /api/embed de Ollama, ya normalizados)."""
    from comun.llm import embed

    if modelo == config.MODELO_EMBEDDINGS:
        return embed_varios(textos).astype(np.float64)
    if modelo not in MODELOS_PERMITIDOS:
        raise ErrorLab(f"El modelo '{modelo}' no está en la lista del laboratorio.",
                       f"Usa uno de: {', '.join(MODELOS_PERMITIDOS)}.", "", 400)
    try:
        return embed(textos, modelo).astype(np.float64)
    except Exception as exc:  # noqa: BLE001
        if "not found" in str(exc).lower():
            raise ErrorLab(f"Ollama está encendido pero falta el modelo '{modelo}'.",
                           f"Descárgalo con: ollama pull {modelo}", "ollama") from exc
        with con_ollama():
            raise


def _unitarias(m: np.ndarray) -> np.ndarray:
    normas = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(normas == 0, 1, normas)


class PeticionCruce(BaseModel):
    filas: list[str] = Field(..., min_length=1, max_length=12)
    columnas: list[str] = Field(..., min_length=1, max_length=12)
    modelos: list[str] = Field(default_factory=lambda: ["bge-m3"], min_length=1, max_length=4)


@router.post("/cruce")
def cruce(p: PeticionCruce):
    """Coseno de cada fila contra cada columna (p. ej. una palabra en distintos contextos frente a sus significados)."""
    filas, columnas = _limpiar(p.filas), _limpiar(p.columnas)
    resultados = []
    for modelo in dict.fromkeys(p.modelos):
        t = time.perf_counter()
        m = _embed_modelo(filas + columnas, modelo)
        ms = _ms(t)
        u = _unitarias(m)
        cos = np.clip(u[: len(filas)] @ u[len(filas):].T, -1.0, 1.0)
        resultados.append({"modelo": modelo, "dimensiones": int(m.shape[1]),
                           "matriz": [[_r(x, 4) for x in fila] for fila in cos], "ms": ms})
    return {"filas": filas, "columnas": columnas, "resultados": resultados}


class PeticionParesModelos(BaseModel):
    pares: list[Pareja] = Field(..., min_length=1, max_length=40)
    modelos: list[str] = Field(default_factory=lambda: ["bge-m3"], min_length=1, max_length=4)


@router.post("/pares_modelos")
def pares_modelos(p: PeticionParesModelos):
    """Coseno de cada pareja de frases con varios modelos de embeddings (una llamada por modelo)."""
    textos = _limpiar([x for par in p.pares for x in (par.a, par.b)])
    unicos = list(dict.fromkeys(textos))
    pos = {txt: i for i, txt in enumerate(unicos)}
    resultados = []
    for modelo in dict.fromkeys(p.modelos):
        t = time.perf_counter()
        u = _unitarias(_embed_modelo(unicos, modelo))
        ms = _ms(t)
        cosenos = [_r(np.clip(u[pos[par.a.strip()]] @ u[pos[par.b.strip()]], -1, 1), 4) for par in p.pares]
        resultados.append({"modelo": modelo, "dimensiones": int(u.shape[1]), "cosenos": cosenos, "ms": ms})
    return {"pares": [{"a": x.a.strip(), "b": x.b.strip()} for x in p.pares], "resultados": resultados}


# ----------------------------------------------------------------------------------------------
def _metricas_busqueda(m: np.ndarray, q: np.ndarray) -> dict:
    """Las 4 métricas de una búsqueda exacta y el orden que da cada una (coseno/punto: mayor = mejor; L2/L1: menor = mejor)."""
    normas = np.linalg.norm(m, axis=1)
    nq = float(np.linalg.norm(q))
    punto = m @ q
    coseno = punto / (normas * nq)
    l2 = np.linalg.norm(m - q, axis=1)
    l1 = np.abs(m - q).sum(axis=1)
    valores = {"coseno": coseno, "punto": punto, "l2": l2, "l1": l1}
    orden = {
        "coseno": np.argsort(-coseno, kind="stable"), "punto": np.argsort(-punto, kind="stable"),
        "l2": np.argsort(l2, kind="stable"), "l1": np.argsort(l1, kind="stable"),
    }
    return {
        "valores": {k: [_r(x, 6) for x in v] for k, v in valores.items()},
        "orden": {k: [int(i) for i in v] for k, v in orden.items()},
        "normas": [_r(x, 4) for x in normas],
        "norma_consulta": _r(nq, 4),
    }


class PeticionBusqueda(BaseModel):
    textos: list[str] = Field(..., min_length=2, max_length=12)
    consulta: str = Field(..., min_length=1, max_length=500)
    incluir_vectores: bool = True


@router.post("/busqueda")
def busqueda(p: PeticionBusqueda):
    """Búsqueda exacta a la vista: matriz M (filas = textos) @ consulta q → puntajes → argsort → top-k.

    `normalizados` usa los vectores de /api/embed (largo 1, como los guarda el curso).
    `sin_normalizar` usa los vectores CRUDOS del endpoint legado /api/embeddings de Ollama (misma dirección,
    largo ≈ 25-27): sirve para ver qué métricas dependen del largo.
    """
    textos = _limpiar(p.textos)
    consulta = _limpiar([p.consulta])[0]
    t = time.perf_counter()
    todo = embed_varios(textos + [consulta]).astype(np.float64)
    ms_embed = _ms(t)
    m, q = todo[:-1], todo[-1]
    # la búsqueda en sí (lo que hace una MiniBase): una multiplicación matriz × vector y un argsort
    t = time.perf_counter()
    sims = m @ q
    orden = np.argsort(-sims, kind="stable")
    us_busqueda = round((time.perf_counter() - t) * 1e6, 1)
    t = time.perf_counter()
    crudos = []
    with con_ollama():
        for texto in textos + [consulta]:
            r = cliente_ollama().embeddings(model=config.MODELO_EMBEDDINGS, prompt=texto)
            crudos.append(r["embedding"])
    ms_legado = _ms(t)
    crudos = np.asarray(crudos, dtype=np.float64)
    salida = {
        "textos": textos,
        "consulta": consulta,
        "dimensiones": int(m.shape[1]),
        "sims": [_r(x, 6) for x in sims],
        "orden": [int(i) for i in orden],
        "normalizados": _metricas_busqueda(m, q),
        "sin_normalizar": _metricas_busqueda(crudos[:-1], crudos[-1]),
        # misma dirección: coseno entre el vector crudo y el normalizado del mismo texto
        "coseno_crudo_vs_normalizado": _r(min(float(_unitarias(crudos[:1])[0] @ m[0]), 1.0), 6),
        "ms_embed": ms_embed,
        "ms_legado": ms_legado,
        "us_busqueda": us_busqueda,
        "modelo": config.MODELO_EMBEDDINGS,
    }
    if p.incluir_vectores:
        salida["matriz"] = [[_r(x, 5) for x in fila] for fila in m]
        salida["vector_consulta"] = [_r(x, 5) for x in q]
    return salida


# ----------------------------------------------------------------------------------------------
class PeticionBucle(BaseModel):
    n: int = Field(5000, ge=100, le=10000)


@router.post("/bucle_vs_matriz")
def bucle_vs_matriz(p: PeticionBucle):
    """Mismo cálculo (n productos punto de 1024 números) con un bucle de Python y con numpy (M @ q)."""
    d = 1024
    rng = np.random.default_rng(42)
    m = _unitarias(rng.standard_normal((p.n, d)))
    q = _unitarias(rng.standard_normal((1, d)))[0]
    filas, ql = m.tolist(), q.tolist()
    t = time.perf_counter()
    sims_bucle = []
    for fila in filas:
        s = 0.0
        for a, b in zip(fila, ql):
            s += a * b
        sims_bucle.append(s)
    ms_bucle = (time.perf_counter() - t) * 1000
    repeticiones = 20
    t = time.perf_counter()
    for _ in range(repeticiones):
        sims_np = m @ q
    ms_numpy = (time.perf_counter() - t) * 1000 / repeticiones
    top_bucle = sorted(range(p.n), key=lambda i: -sims_bucle[i])[:5]
    top_np = [int(i) for i in np.argsort(-sims_np, kind="stable")[:5]]
    return {
        "n": p.n, "dimensiones": d, "multiplicaciones": p.n * d,
        "ms_bucle": round(ms_bucle, 1), "ms_numpy": round(ms_numpy, 3),
        "veces_mas_rapido": round(ms_bucle / max(ms_numpy, 1e-6)),
        "mismo_top5": top_bucle == top_np, "top5": top_np,
        "diferencia_maxima": float(np.max(np.abs(np.asarray(sims_bucle) - sims_np))),
    }


# ----------------------------------------------------------------------------------------------
_cache_aniso: dict[str, dict] = {}


def _histograma(cosenos: np.ndarray) -> dict:
    bordes = np.round(np.arange(-0.3, 1.0001, 0.05), 2)
    cuentas, _ = np.histogram(np.clip(cosenos, -0.3, 1.0), bins=bordes)
    return {
        "bordes": [float(b) + 0.0 for b in bordes], "cuentas": [int(c) for c in cuentas],
        "media": _r(cosenos.mean(), 4), "desviacion": _r(cosenos.std(), 4),
        "min": _r(cosenos.min(), 4), "max": _r(cosenos.max(), 4),
        "negativos": int((cosenos < 0).sum()), "n": int(cosenos.size),
    }


class PeticionAniso(BaseModel):
    modelos: list[str] = Field(default_factory=lambda: ["bge-m3", "nomic-embed-text", "all-minilm"],
                               min_length=1, max_length=4)


@router.post("/anisotropia")
def anisotropia(p: PeticionAniso):
    """Cosenos de todos los pares de los 40 trozos del laboratorio, por modelo, frente a vectores gaussianos al azar."""
    textos = [t["texto"] for t in trozos_documentos()]
    iu = np.triu_indices(len(textos), k=1)
    resultados = []
    for modelo in dict.fromkeys(p.modelos):
        if modelo not in _cache_aniso:
            t = time.perf_counter()
            u = _unitarias(_embed_modelo(textos, modelo))
            ms = _ms(t)
            _cache_aniso[modelo] = {"modelo": modelo, "dimensiones": int(u.shape[1]), "ms": ms,
                                    **_histograma((u @ u.T)[iu])}
        resultados.append(_cache_aniso[modelo])
    rng = np.random.default_rng(7)
    g = _unitarias(rng.standard_normal((len(textos), 1024)))
    azar = {"modelo": "al azar (gaussiano)", "dimensiones": 1024, "ms": 0.0, **_histograma((g @ g.T)[iu])}
    return {"textos": len(textos), "pares": int(iu[0].size), "resultados": resultados, "azar": azar}
