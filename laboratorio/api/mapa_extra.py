"""Endpoints de los experimentos "🔎 Profundizar" de la estación #mapa.

Todo se calcula en memoria con numpy sobre los 40 trozos de lab_nebula (nunca se escribe en Qdrant).

- POST /api/mapa/proyeccion    PCA / t-SNE / UMAP (+ semilla, bge-m3 o nomic) y acuerdo de vecinos con el espacio original
- GET  /api/mapa/grupos        centroides por documento + k-means (k = 2..10) con pureza frente a los documentos reales
- POST /api/mapa/duplicados    inyecta copias y avisos legales: top-k antes, con duplicados y tras deduplicar (hash + coseno)
- GET  /api/mapa/mmr_curva     MMR (λ = 1 / 0,7 / 0,5 / 0,3) y group_by sobre las preguntas de evaluación
- POST /api/mapa/hubs          "trozos populares": cuántas veces sale cada trozo en el top-5 (original / centrado / sin índice)
- POST /api/mapa/bm25_stats    lo necesario para recalcular BM25 en el navegador con cualquier k1 y b (frecuencias, IDF, largos)
- POST /api/mapa/tipeo         mete errores de tipeo en la pregunta y compara posiciones vectorial vs BM25
- GET  /api/mapa/tipeo_curva   hit@5 según el nº de errores por palabra: bge-m3 vs nomic vs BM25
- GET  /api/mapa/fusion_curva  fusión ponderada α (min-max / z-score) vs RRF (constante 10 / 60 / 200): hit@3 y MRR

Las preguntas de evaluación son las de datos/evaluacion.json. Un trozo es "correcto" para una pregunta si es de su
fuente y contiene el texto de `debe_contener` (el mismo criterio que usa el nivel 5).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import threading
import time
import unicodedata

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from comun import config
from comun.texto import tokenizar

from laboratorio.compartido import ErrorLab, cliente_ollama, con_ollama, embed_varios, proyectar_vector, puntos_coleccion

router = APIRouter(prefix="/mapa", tags=["mapa"])

MODELOS = {"bge-m3": "bge-m3", "nomic-embed-text": "nomic-embed-text"}
PREFIJO_DOC = {"nomic-embed-text": "search_document: "}
PREFIJO_CONSULTA = {"nomic-embed-text": "search_query: "}
CANDIDATOS = 20
CONSTANTE_RRF = 60

# Palabras vacías (sin tildes) para la variante "quitar palabras vacías" de BM25.
VACIAS = set("""
a al algo algun alguna algunas alguno algunos ante antes asi aun bajo bien cada como con contra cual cuales cuando de del
desde donde dos durante e el ella ellas ello ellos en entre era eres es esa esas ese eso esos esta estan estas este esto
estos fue fueron ha hace hacen hacer han hasta hay la las le les lo los mas me mi mis mucho muy nada ni no nos o os otra
otras otro otros para pero poco por porque que quien se sea segun ser si sin sobre solo son su sus tambien tan te tiene
tienen todo todos tu tus un una uno unos usted y ya cuanto cuanta cuantos cuantas puede pueden debe deben cualquier
cuenta toda todas mismo misma vez veces
""".split())

_cache: dict = {}
_lock = threading.Lock()


def _r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 1)


def _norm_filas(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def _datos() -> dict:
    return puntos_coleccion()


def _cache_de(clave: str, datos: dict, calcular):
    """Cachea un valor mientras no cambie la colección (puntos_coleccion devuelve el mismo objeto)."""
    with _lock:
        hit = _cache.get(clave)
        if hit and hit[0] is datos:
            return hit[1]
    valor = calcular()
    with _lock:
        _cache[clave] = (datos, valor)
    return valor


# ----------------------------------------------------------------------------------------------
# Embeddings (bge-m3 o nomic) con caché
# ----------------------------------------------------------------------------------------------
def _embed_modelo(textos: list[str], modelo: str) -> np.ndarray:
    if modelo == "bge-m3":
        return _norm_filas(embed_varios(textos))
    from comun import embed

    with con_ollama():
        try:
            return _norm_filas(embed(textos, modelo=modelo))
        except Exception as exc:  # noqa: BLE001
            if "not found" in str(exc).lower():
                raise ErrorLab(f"Falta el modelo '{modelo}' en Ollama.", f"Descárgalo con: ollama pull {modelo}", "ollama") from exc
            raise


def _matriz(modelo: str = "bge-m3") -> np.ndarray:
    datos = _datos()
    if modelo == "bge-m3":
        return _norm_filas(datos["matriz"])
    pref = PREFIJO_DOC.get(modelo, "")
    return _cache_de(f"matriz:{modelo}", datos, lambda: _embed_modelo([pref + p["texto"] for p in datos["puntos"]], modelo))


_cache_consultas: dict[tuple[str, str], np.ndarray] = {}


def _consultas(textos: list[str], modelo: str = "bge-m3") -> np.ndarray:
    """Vectores (normalizados) de varias consultas; con nomic se antepone 'search_query: '."""
    faltan = [t for t in dict.fromkeys(textos) if (modelo, t) not in _cache_consultas]
    if faltan:
        pref = PREFIJO_CONSULTA.get(modelo, "")
        for i in range(0, len(faltan), 64):
            lote = faltan[i:i + 64]
            vs = _embed_modelo([pref + t for t in lote], modelo)
            for t, v in zip(lote, vs):
                _cache_consultas[(modelo, t)] = v
    return np.array([_cache_consultas[(modelo, t)] for t in textos])


# ----------------------------------------------------------------------------------------------
# Preguntas de evaluación
# ----------------------------------------------------------------------------------------------
def _evaluacion() -> dict:
    datos = _datos()

    def calcular():
        try:
            crudo = json.loads(config.ARCHIVO_EVALUACION.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ErrorLab("No pude leer datos/evaluacion.json.", "Comprueba que el archivo existe y es JSON válido.", "lab", 500) from exc
        dentro, fuera = [], []
        for p in crudo.get("preguntas", []):
            if p.get("fuera_de_dominio") or not p.get("debe_contener"):
                fuera.append({"id": p.get("id"), "pregunta": p["pregunta"]})
                continue
            rel = [i for i, pt in enumerate(datos["puntos"]) if p["debe_contener"] in pt["texto"] and pt["fuente"] == p.get("fuente")]
            if rel:
                dentro.append({"id": p.get("id"), "pregunta": p["pregunta"], "fuente": p.get("fuente"), "relevantes": rel})
        return {"dentro": dentro, "fuera": fuera}

    return _cache_de("evaluacion", datos, calcular)


def _orden(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")


def _posiciones(scores: np.ndarray) -> np.ndarray:
    """posiciones[i] = puesto (1 = mejor) del trozo i."""
    orden = _orden(scores)
    pos = np.empty(len(orden), dtype=int)
    pos[orden] = np.arange(1, len(orden) + 1)
    return pos


def _hit_mrr(scores: np.ndarray, relevantes: list[int], k: int) -> tuple[int, float]:
    pos = _posiciones(scores)
    mejor = min(int(pos[r]) for r in relevantes)
    return int(mejor <= k), (1.0 / mejor if mejor <= 10 else 0.0)


# ----------------------------------------------------------------------------------------------
# BM25 con variantes de tokenización
# ----------------------------------------------------------------------------------------------
def _quitar_tildes(t: str) -> str:
    t = unicodedata.normalize("NFD", t)
    return unicodedata.normalize("NFC", "".join(c for c in t if unicodedata.category(c) != "Mn"))


def _tokens(texto: str, quitar_tildes: bool = True, quitar_vacias: bool = False) -> list[str]:
    if quitar_tildes:
        toks = tokenizar(texto)  # exactamente lo que usa el curso (comun.tokenizar)
    else:
        toks = re.findall(r"[a-z0-9áéíóúüñ]+(?:-[a-z0-9áéíóúüñ]+)*", unicodedata.normalize("NFC", texto.lower()))
    if quitar_vacias:
        toks = [t for t in toks if _quitar_tildes(t) not in VACIAS]
    return toks


def _bm25(quitar_tildes: bool = True, quitar_vacias: bool = False, k1: float = 1.5, b: float = 0.75):
    from rank_bm25 import BM25Okapi

    datos = _datos()
    clave = f"bm25:{quitar_tildes}:{quitar_vacias}:{k1}:{b}"
    return _cache_de(clave, datos, lambda: BM25Okapi([_tokens(p["texto"], quitar_tildes, quitar_vacias) for p in datos["puntos"]], k1=k1, b=b))


def _bm25_scores(pregunta: str, **kw) -> np.ndarray:
    tq, tv = kw.pop("quitar_tildes", True), kw.pop("quitar_vacias", False)
    bm = _bm25(tq, tv, **kw)
    return np.asarray(bm.get_scores(_tokens(pregunta, tq, tv)), dtype=np.float64)


# ==============================================================================================
# N2.31 · PROYECCIONES: PCA vs t-SNE vs UMAP
# ==============================================================================================
def _pca2(x: np.ndarray) -> tuple[np.ndarray, list[float]]:
    c = x - x.mean(axis=0)
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    var = (s**2) / np.sum(s**2)
    comp = vt[:2].copy()
    for i in range(2):  # mismo criterio de signo que compartido._calcular_pca
        if comp[i][np.argmax(np.abs(comp[i]))] < 0:
            comp[i] *= -1
    return c @ comp.T, [float(var[0]), float(var[1])]


def _umap_minimo(x: np.ndarray, vecinos: int, semilla: int, epocas: int = 500, negativos: int = 5) -> np.ndarray:
    """UMAP mínimo (McInnes, Healy y Melville, 2018) escrito para el laboratorio, con los mismos pasos que umap-learn:
    1) grafo difuso de k vecinos (rho = distancia al vecino más cercano, sigma por búsqueda binaria: suma de pesos = log2 k);
    2) unión difusa simétrica P = W + Wᵀ − W∘Wᵀ;  3) inicio espectral (vectores propios del laplaciano);
    4) descenso de gradiente estocástico: cada arista atrae con frecuencia ∝ su peso y se empujan `negativos` puntos al azar
       (la semilla decide ese azar). Curva 1/(1 + a·d^(2b)) con a = 1,577 y b = 0,8951 (min_dist = 0,1)."""
    n = len(x)
    k = max(2, min(vecinos, n - 1))
    dist = np.clip(1 - x @ x.T, 0, None)  # distancia coseno
    np.fill_diagonal(dist, np.inf)
    idx = np.argsort(dist, axis=1)[:, :k]
    w = np.zeros((n, n))
    objetivo = math.log2(k)
    for i in range(n):
        d = dist[i, idx[i]]
        rho = d.min()
        lo, hi, sigma = 0.0, np.inf, 1.0
        for _ in range(64):
            s = np.exp(-np.maximum(0, d - rho) / sigma).sum()
            if abs(s - objetivo) < 1e-5:
                break
            if s > objetivo:
                hi = sigma
                sigma = (lo + hi) / 2
            else:
                lo = sigma
                sigma = sigma * 2 if hi == np.inf else (lo + hi) / 2
        w[i, idx[i]] = np.exp(-np.maximum(0, d - rho) / sigma)
    p = w + w.T - w * w.T
    a, b_ = 1.577, 0.8951
    grado = p.sum(axis=1)
    dm = np.diag(1 / np.sqrt(np.where(grado == 0, 1, grado)))
    _, vecs = np.linalg.eigh(np.eye(n) - dm @ p @ dm)
    y = vecs[:, 1:3]
    y = 10 * (y - y.min(axis=0)) / np.where(np.ptp(y, axis=0) == 0, 1, np.ptp(y, axis=0))
    rng = np.random.default_rng(semilla)
    y = y + rng.normal(scale=1e-4, size=y.shape)
    fil, col = np.nonzero(p)
    prob = p[fil, col] / p.max()
    for e in range(epocas):
        alfa = 1.0 - e / epocas
        m = rng.random(len(fil)) < prob
        ii, jj = fil[m], col[m]
        dif = y[ii] - y[jj]
        d2 = np.sum(dif**2, axis=1)
        coef = np.where(d2 > 0, (-2 * a * b_ * np.power(d2, b_ - 1, where=d2 > 0, out=np.zeros_like(d2))) / (1 + a * d2**b_), 0)
        g = np.clip(coef[:, None] * dif, -4, 4) * alfa
        np.add.at(y, ii, g)
        np.add.at(y, jj, -g)
        ii2 = np.repeat(ii, negativos)
        kk = rng.integers(0, n, len(ii2))
        ok = kk != ii2
        ii2, kk = ii2[ok], kk[ok]
        dif = y[ii2] - y[kk]
        d2 = np.sum(dif**2, axis=1)
        coef = (2 * b_) / ((0.001 + d2) * (1 + a * d2**b_))
        np.add.at(y, ii2, np.clip(coef[:, None] * dif, -4, 4) * alfa)
    return y


def _alinear(y: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Procrustes: gira/refleja y escala `y` para que se parezca lo más posible a `ref` (no cambia vecinos)."""
    yc = y - y.mean(axis=0)
    rc = ref - ref.mean(axis=0)
    u, _, vt = np.linalg.svd(yc.T @ rc)
    r = u @ vt
    z = yc @ r
    return z / (np.sqrt((z**2).sum(axis=1).mean()) or 1)


def _acuerdo(x: np.ndarray, y: np.ndarray, k: int = 5) -> np.ndarray:
    """Para cada punto: qué fracción de sus k vecinos de verdad (coseno en el espacio original) siguen siendo
    sus k vecinos en el mapa 2D (distancia euclidiana)."""
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    d2 = np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    v_orig = np.argsort(-sim, axis=1)[:, :k]
    v_mapa = np.argsort(d2, axis=1)[:, :k]
    return np.array([len(set(a) & set(b)) / k for a, b in zip(v_orig, v_mapa)])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


class PeticionProyeccion(BaseModel):
    metodo: str = Field("pca", pattern="^(pca|tsne|umap)$")
    semilla: int = Field(0, ge=0, le=9999)
    perplejidad: int = Field(10, ge=2, le=35)
    vecinos: int = Field(10, ge=2, le=30)
    modelo: str = Field("bge-m3", pattern="^(bge-m3|nomic-embed-text)$")


@router.post("/proyeccion")
def proyeccion(p: PeticionProyeccion):
    """Proyecta los trozos a 2D con PCA, t-SNE o UMAP y mide cuánto se parecen los vecinos del mapa a los de verdad."""
    t = time.perf_counter()
    datos = _datos()
    x = _matriz(p.modelo)
    n = len(x)
    if n < 6:
        raise ErrorLab("Hay muy pocos trozos para proyectar.", "Prepara los datos en el Panel de control.", "qdrant", 409)
    ms_embed = _ms(t)
    t = time.perf_counter()
    ref, var = _pca2(x)
    if p.metodo == "pca":
        y = ref
        detalle = {"varianza_explicada": [_r(var[0]), _r(var[1])], "varianza_mapa": _r(var[0] + var[1])}
    elif p.metodo == "tsne":
        from sklearn.manifold import TSNE

        perp = min(p.perplejidad, n - 1)
        y = TSNE(n_components=2, perplexity=perp, metric="cosine", init="random", random_state=p.semilla, max_iter=1000).fit_transform(x)
        detalle = {"perplejidad": perp, "init": "random", "max_iter": 1000}
    else:
        y = _umap_minimo(x, p.vecinos, p.semilla)
        detalle = {"vecinos": min(p.vecinos, n - 1), "min_dist": 0.1, "epocas": 500, "implementacion": "UMAP mínimo del laboratorio (mismo algoritmo que umap-learn)"}
    y = _alinear(np.asarray(y, dtype=np.float64), ref)
    ms_proy = _ms(t)

    acuerdo = _acuerdo(x, y, 5)
    sim = x @ x.T
    # Spearman entre distancias del mapa y distancias coseno reales (todas las parejas): ¿se conserva lo global?
    iu = np.triu_indices(n, 1)
    d_mapa = np.sqrt(np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1))[iu]
    rho = _spearman(d_mapa, (1 - sim)[iu])
    # par engañoso: vecinos más cercanos en el mapa cuyo coseno real es el más bajo
    d2 = np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    s_sin = sim.copy()
    np.fill_diagonal(s_sin, -np.inf)
    rango_real = np.argsort(np.argsort(-s_sin, axis=1), axis=1) + 1  # rango_real[i, j] = puesto de j entre los vecinos de verdad de i
    peor = None
    for i in range(n):
        j = int(np.argmin(d2[i]))
        if peor is None or sim[i, j] < peor[2]:
            peor = (i, j, float(sim[i, j]))
    i, j, c = peor
    ids = [pt["id"] for pt in datos["puntos"]]
    vec_reales = np.argsort(-s_sin, axis=1)[:, :5]
    vec_mapa = np.argsort(d2, axis=1)[:, :5]
    puntos = [{"id": pt["id"], "x": _r(y[k, 0], 5), "y": _r(y[k, 1], 5), "acuerdo": _r(acuerdo[k], 2),
               "vecinos_reales": [ids[int(j)] for j in vec_reales[k]], "vecinos_mapa": [ids[int(j)] for j in vec_mapa[k]]}
              for k, pt in enumerate(datos["puntos"])]
    return {
        "metodo": p.metodo, "modelo": p.modelo, "semilla": p.semilla, "dimensiones": int(x.shape[1]), "n": n,
        "puntos": puntos,
        "acuerdo_medio": _r(acuerdo.mean(), 3),
        "acuerdo_azar": _r(5 / (n - 1), 3),
        "spearman_global": _r(rho, 3),
        "par_enganoso": {
            "a": datos["puntos"][i]["id"], "b": datos["puntos"][j]["id"], "coseno": _r(c, 3),
            "puesto_real": int(rango_real[i, j]), "coseno_medio": _r(sim[iu].mean(), 3),
        },
        **detalle,
        "tiempos": {"ms_embed": ms_embed, "ms_proyeccion": ms_proy},
    }


# ==============================================================================================
# N3.08 · CENTROIDES Y K-MEANS
# ==============================================================================================
@router.get("/grupos")
def grupos(semilla: int = 0):
    """Centroides por documento, clasificación de preguntas por el centroide más cercano y k-means con k = 2..10."""
    from sklearn.cluster import KMeans

    t = time.perf_counter()
    datos = _datos()
    x = _matriz("bge-m3")
    xy = datos["xy"]
    fuentes = datos["fuentes"]
    etiquetas_reales = np.array([fuentes.index(p["fuente"]) for p in datos["puntos"]])
    n = len(x)

    # centroides por documento (promedio de sus vectores) y su posición en el mapa
    centroides = []
    c_vec = []
    for i_f, f in enumerate(fuentes):
        idx = np.where(etiquetas_reales == i_f)[0]
        c = x[idx].mean(axis=0)
        cn = c / (np.linalg.norm(c) or 1)
        c_vec.append(cn)
        cos_miembros = x[idx] @ cn
        centroides.append({
            "fuente": f, "fuente_indice": i_f, "n": int(len(idx)), "xy": proyectar_vector(c),
            "norma_promedio": _r(np.linalg.norm(c), 3),
            "coseno_medio_miembros": _r(cos_miembros.mean(), 3), "coseno_min_miembros": _r(cos_miembros.min(), 3),
        })
    c_vec = np.array(c_vec)

    # clasificar preguntas por centroide más cercano vs por el trozo más cercano
    ev = _evaluacion()["dentro"]
    q = _consultas([e["pregunta"] for e in ev])
    clasif = []
    ac_c = ac_t = 0
    for e, v in zip(ev, q):
        sc = c_vec @ v
        pred_c = fuentes[int(np.argmax(sc))]
        pred_t = datos["puntos"][int(np.argmax(x @ v))]["fuente"]
        ac_c += pred_c == e["fuente"]
        ac_t += pred_t == e["fuente"]
        clasif.append({"id": e["id"], "pregunta": e["pregunta"], "real": e["fuente"], "por_centroide": pred_c,
                       "coseno_centroide": _r(sc.max(), 3), "por_trozo": pred_t})

    # el promedio de dos cosas distintas no representa a ninguna: mascotas + precios de cafés
    def buscar_seccion(sub):
        return next((i for i, p in enumerate(datos["puntos"]) if sub in p["seccion"]), None)

    ia, ib = buscar_seccion("mascota"), buscar_seccion("Cafés clásicos")
    mezcla = None
    if ia is not None and ib is not None:
        m = (x[ia] + x[ib]) / 2
        mn = m / np.linalg.norm(m)
        sims = x @ mn
        orden = _orden(sims)[:4]
        mezcla = {
            "a": datos["puntos"][ia]["id"], "b": datos["puntos"][ib]["id"], "xy": proyectar_vector(m),
            "coseno_a": _r(sims[ia], 3), "coseno_b": _r(sims[ib], 3), "coseno_a_b": _r(x[ia] @ x[ib], 3),
            "vecinos": [{"id": datos["puntos"][int(i)]["id"], "coseno": _r(sims[i], 3)} for i in orden],
        }

    # k-means para k = 2..10
    kmeans = []
    for k in range(2, min(10, n - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=semilla).fit(x)
        lab = km.labels_
        grupos_k = []
        aciertos = 0
        for g in range(k):
            idx = np.where(lab == g)[0]
            conteo = np.bincount(etiquetas_reales[idx], minlength=len(fuentes))
            dom = int(np.argmax(conteo))
            aciertos += int(conteo[dom])
            grupos_k.append({"grupo": g, "n": int(len(idx)), "xy": [_r(xy[idx, 0].mean(), 5), _r(xy[idx, 1].mean(), 5)],
                             "dominante": fuentes[dom], "fuente_indice": dom, "pureza": _r(conteo[dom] / len(idx), 3),
                             "por_fuente": [int(c) for c in conteo]})
        kmeans.append({"k": k, "etiquetas": [int(v) for v in lab], "pureza": _r(aciertos / n, 3),
                       "inercia": _r(km.inertia_, 3), "iteraciones": int(km.n_iter_), "grupos": grupos_k})
    return {
        "fuentes": fuentes, "n": n, "semilla": semilla, "centroides": centroides,
        "clasificacion": {"preguntas": clasif, "precision_centroide": _r(ac_c / len(ev), 3), "precision_trozo": _r(ac_t / len(ev), 3), "n": len(ev)},
        "mezcla": mezcla, "kmeans": kmeans, "ms": _ms(t),
    }


# ==============================================================================================
# N4.04 · DUPLICADOS  (+ N5.34 MMR sobre el corpus con duplicados)
# ==============================================================================================
def _normalizar_texto(t: str) -> str:
    t = re.sub(r"[*_#>`|]", "", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def _hash(t: str) -> str:
    return hashlib.sha1(_normalizar_texto(t).encode("utf-8")).hexdigest()[:10]


def _inyectados() -> list[dict]:
    """5 copias levemente distintas del trozo de mascotas + un aviso legal por documento (lo típico de un corpus real)."""
    datos = _datos()
    pts = datos["puntos"]
    i_m = next((i for i, p in enumerate(pts) if "mascota" in p["seccion"].lower()), None)
    salida = []
    if i_m is not None:
        base = pts[i_m]
        cab, _, cuerpo = base["texto"].partition("\n")
        variantes = [
            ("espacios y saltos de línea de más", f"{cab}\n\n{cuerpo.replace('. ', '.  ')}\n"),
            ("con negritas de Markdown", f"{cab}\n**{cuerpo.split('.')[0]}.**{cuerpo[len(cuerpo.split('.')[0]) + 1:]}"),
            ("con un prefijo «Actualización»", f"{cab}\nActualización 2026: {cuerpo}"),
            ("con el orden de dos palabras cambiado", f"{cab}\n{cuerpo.replace('perros y gatos', 'gatos y perros')}"),
            ("con una frase de cortesía al final", f"{cab}\n{cuerpo} Gracias por tu comprensión."),
        ]
        for j, (como, texto) in enumerate(variantes, start=1):
            salida.append({"id": f"dup-copia-{j}", "tipo": "copia", "como": como, "copia_de": base["id"],
                           "fuente": base["fuente"], "seccion": base["seccion"], "texto": texto})
    titulos = {}
    for p in pts:
        titulos.setdefault(p["fuente"], p["texto"].split("\n")[0].split(" — ")[0])
    for j, f in enumerate(datos["fuentes"], start=1):
        salida.append({"id": f"dup-aviso-{j}", "tipo": "aviso", "como": "aviso legal repetido al final de cada documento", "copia_de": None,
                       "fuente": f, "seccion": "Aviso legal",
                       "texto": f"{titulos.get(f, f)} — Aviso legal\nEste documento es propiedad de Nébula Café SpA. Queda prohibida su "
                                "reproducción total o parcial sin autorización. La información puede cambiar sin previo aviso."})
    return salida


def _corpus_duplicados() -> dict:
    datos = _datos()

    def calcular():
        iny = _inyectados()
        v = _norm_filas(embed_varios([d["texto"] for d in iny])) if iny else np.zeros((0, datos["matriz"].shape[1]))
        for d, xy in zip(iny, v):
            d["xy"] = proyectar_vector(xy)
        return {"inyectados": iny, "vectores": v}

    return _cache_de("duplicados", datos, calcular)


def _deduplicar(textos: list[str], m: np.ndarray, umbral: float) -> tuple[list[int], list[dict], list[dict]]:
    """Paso 1: hash del texto normalizado (copias exactas). Paso 2: coseno ≥ umbral con uno ya conservado.
    Recorre en orden (los originales van primero), así siempre se queda el original."""
    vistos: dict[str, int] = {}
    por_hash, por_coseno, quedan = [], [], []
    for i, t in enumerate(textos):
        hsh = _hash(t)
        if hsh in vistos:
            por_hash.append({"i": i, "igual_a": vistos[hsh], "hash": hsh})
            continue
        vistos[hsh] = i
        if quedan:
            sims = m[quedan] @ m[i]
            j = int(np.argmax(sims))
            if sims[j] >= umbral:
                por_coseno.append({"i": i, "parecido_a": quedan[j], "coseno": _r(sims[j], 4)})
                continue
        quedan.append(i)
    return quedan, por_hash, por_coseno


class PeticionDuplicados(BaseModel):
    pregunta: str = Field("¿Puedo ir al café con mi perro?", min_length=1, max_length=500)
    umbral: float = Field(0.95, ge=0.8, le=0.999)
    k: int = Field(5, ge=1, le=10)
    incluir_vectores: bool = False


@router.post("/duplicados")
def duplicados(p: PeticionDuplicados):
    """Top-k con el corpus limpio, con duplicados inyectados y tras deduplicar (hash + coseno)."""
    t = time.perf_counter()
    datos = _datos()
    pts = datos["puntos"]
    x = _matriz("bge-m3")
    cd = _corpus_duplicados()
    iny = cd["inyectados"]
    m = np.vstack([x, cd["vectores"]]) if len(iny) else x
    meta = [{"id": pt["id"], "fuente": pt["fuente"], "seccion": pt["seccion"], "tipo": "original"} for pt in pts] + \
           [{"id": d["id"], "fuente": d["fuente"], "seccion": d["seccion"], "tipo": d["tipo"]} for d in iny]
    textos = [pt["texto"] for pt in pts] + [d["texto"] for d in iny]
    n0 = len(pts)
    quedan, por_hash, por_coseno = _deduplicar(textos, m, p.umbral)
    quedan_set = set(quedan)
    # ¿qué originales se borrarían con este umbral? (umbral demasiado bajo)
    _, _, coseno_orig = _deduplicar(textos[:n0], x, p.umbral)
    s_orig = x @ x.T
    np.fill_diagonal(s_orig, -1)
    io, jo = np.unravel_index(np.argmax(s_orig), s_orig.shape)

    q = _consultas([p.pregunta])[0]
    sims = m @ q

    def top(indices):
        ind = np.array(sorted(indices, key=lambda i: -sims[i]))[:p.k]
        items = [{**meta[i], "score": _r(sims[i], 4)} for i in ind]
        return {"items": items, "fuentes_distintas": len({it["fuente"] for it in items}),
                "trozos_distintos": len({(it["fuente"], it["seccion"]) if it["tipo"] != "aviso" else ("aviso", "aviso") for it in items}),
                "inyectados": sum(it["tipo"] != "original" for it in items)}

    tops = {"limpio": top(range(n0)), "con_duplicados": top(range(len(m))), "deduplicado": top(quedan)}

    # métricas con las preguntas de evaluación
    ev = _evaluacion()["dentro"]
    qv = _consultas([e["pregunta"] for e in ev])
    metr = {}
    for nombre, ind in (("limpio", list(range(n0))), ("con_duplicados", list(range(len(m)))), ("deduplicado", quedan)):
        ind_arr = np.array(ind)
        hits, fdist, iny_top = 0, 0, 0
        for e, v in zip(ev, qv):
            s = m[ind_arr] @ v
            orden = ind_arr[_orden(s)[:p.k]]
            rel = set(e["relevantes"])
            # una copia de un trozo correcto también cuenta como acierto (contiene la respuesta)
            rel |= {n0 + j for j, d in enumerate(iny) if d.get("copia_de") in {pts[r]["id"] for r in e["relevantes"]}}
            hits += any(int(i) in rel for i in orden)
            fdist += len({meta[int(i)]["fuente"] for i in orden})
            iny_top += sum(meta[int(i)]["tipo"] != "original" for i in orden)
        metr[nombre] = {"hit": _r(hits / len(ev), 3), "fuentes_distintas_media": _r(fdist / len(ev), 2),
                        "inyectados_en_top_media": _r(iny_top / len(ev), 2), "n_trozos": len(ind)}
    salida = {
        "pregunta": p.pregunta, "k": p.k, "umbral": p.umbral, "n_original": n0,
        "inyectados": [{k: d[k] for k in ("id", "tipo", "como", "copia_de", "fuente", "seccion", "texto", "xy")} | {"hash": _hash(d["texto"])} for d in iny],
        "hash_original": {pt["id"]: _hash(pt["texto"]) for pt in pts if any(d.get("copia_de") == pt["id"] for d in iny)},
        "dedup": {
            "por_hash": [{"id": meta[d["i"]]["id"], "igual_a": meta[d["igual_a"]]["id"], "hash": d["hash"]} for d in por_hash],
            "por_coseno": [{"id": meta[d["i"]]["id"], "parecido_a": meta[d["parecido_a"]]["id"], "coseno": d["coseno"]} for d in por_coseno],
            "quedan": len(quedan), "originales_borrados": [{"id": meta[d["i"]]["id"], "parecido_a": meta[d["parecido_a"]]["id"], "coseno": d["coseno"]} for d in coseno_orig],
            "max_coseno_entre_originales": {"a": pts[int(io)]["id"], "b": pts[int(jo)]["id"], "coseno": _r(s_orig[io, jo], 4)},
        },
        "consulta_xy": proyectar_vector(q),
        "scores": {meta[i]["id"]: _r(sims[i], 4) for i in range(len(m))},
        "quedan": [meta[i]["id"] for i in range(len(m)) if i in quedan_set],
        "top": tops, "metricas": metr, "n_preguntas": len(ev), "ms": _ms(t),
    }
    if p.incluir_vectores:
        salida["vectores_inyectados"] = {d["id"]: [round(float(v), 6) for v in vec] for d, vec in zip(iny, cd["vectores"])}
    return salida


def _mmr(q: np.ndarray, m: np.ndarray, candidatos: np.ndarray, k: int, lam: float) -> list[int]:
    """Maximal Marginal Relevance (Carbonell y Goldstein, 1998): λ·sim(q, d) − (1 − λ)·max sim(d, ya elegidos)."""
    elegidos: list[int] = []
    resto = list(candidatos)
    rel = m @ q
    while resto and len(elegidos) < k:
        if not elegidos:
            mejor = max(resto, key=lambda i: rel[i])
        else:
            mejor = max(resto, key=lambda i: lam * rel[i] - (1 - lam) * max(float(m[i] @ m[j]) for j in elegidos))
        elegidos.append(int(mejor))
        resto.remove(mejor)
    return elegidos


@router.get("/mmr_curva")
def mmr_curva(duplicados: bool = False, k: int = 5):
    """Con las preguntas de evaluación: fuentes distintas, redundancia y hit@k para λ = 1 / 0,7 / 0,5 / 0,3 y group_by."""
    t = time.perf_counter()
    datos = _datos()
    pts = datos["puntos"]
    x = _matriz("bge-m3")
    n0 = len(pts)
    fuentes = [pt["fuente"] for pt in pts]
    copia_de = {}
    if duplicados:
        cd = _corpus_duplicados()
        m = np.vstack([x, cd["vectores"]])
        fuentes += [d["fuente"] for d in cd["inyectados"]]
        copia_de = {n0 + j: d.get("copia_de") for j, d in enumerate(cd["inyectados"])}
    else:
        m = x
    ids = [pt["id"] for pt in pts]
    ev = _evaluacion()["dentro"]
    qv = _consultas([e["pregunta"] for e in ev])
    variantes = [("λ = 1 (sin MMR)", 1.0), ("λ = 0,7", 0.7), ("λ = 0,5", 0.5), ("λ = 0,3", 0.3), ("group_by fuente", None)]
    filas = []
    for nombre, lam in variantes:
        hits = fd = red = 0.0
        for e, v in zip(ev, qv):
            s = m @ v
            cand = _orden(s)[:CANDIDATOS]
            if lam is None:  # el mejor trozo de cada fuente, ordenados por score
                vistos, sel = set(), []
                for i in cand:
                    if fuentes[i] not in vistos:
                        vistos.add(fuentes[i])
                        sel.append(int(i))
                    if len(sel) == k:
                        break
            else:
                sel = _mmr(v, m, cand, k, lam)
            rel = set(e["relevantes"]) | {i for i, c in copia_de.items() if c in {ids[r] for r in e["relevantes"]}}
            hits += any(i in rel for i in sel)
            fd += len({fuentes[i] for i in sel})
            if len(sel) > 1:
                sub = m[sel] @ m[sel].T
                red += sub[np.triu_indices(len(sel), 1)].mean()
        nq = len(ev)
        filas.append({"variante": nombre, "lambda": lam, "hit": _r(hits / nq, 3), "fuentes_distintas": _r(fd / nq, 2), "redundancia": _r(red / nq, 3)})
    return {"duplicados": duplicados, "k": k, "candidatos": CANDIDATOS, "n_preguntas": len(ev), "filas": filas, "ms": _ms(t)}


# ==============================================================================================
# N5.18 · HUBS: TROZOS POPULARES
# ==============================================================================================
_generadas: dict = {}


def _preguntas_generadas() -> tuple[list[str], str | None]:
    """10 preguntas por documento escritas por gemma3:4b (una sola vez por sesión del servidor)."""
    if _generadas.get("lista"):
        return _generadas["lista"], None
    from comun import cargar_documentos

    preguntas: list[str] = []
    aviso = None
    try:
        with con_ollama():
            for d in cargar_documentos():
                r = cliente_ollama().chat(
                    model=config.MODELO_LLM, format="json", options={"temperature": 0.3, "seed": 7},
                    messages=[{"role": "user", "content": (
                        "Lee este documento y escribe 10 preguntas variadas y cortas, en español, que un cliente o un empleado "
                        "podría hacer y que el documento responde. Devuelve SOLO un JSON {\"preguntas\": [\"...\"]}.\n\n" + d["texto"])}],
                )
                try:
                    lista = json.loads(r.message.content).get("preguntas", [])
                except Exception:  # noqa: BLE001
                    lista = []
                preguntas += [str(q).strip() for q in lista if isinstance(q, str) and q.strip()][:10]
    except ErrorLab as e:
        aviso = f"No pude generar preguntas con {config.MODELO_LLM}: {e.mensaje if hasattr(e, 'mensaje') else e}"
    if preguntas:
        _generadas["lista"] = list(dict.fromkeys(preguntas))
    return _generadas.get("lista", []), aviso


class PeticionHubs(BaseModel):
    generadas: bool = True
    k: int = Field(5, ge=1, le=10)


@router.post("/hubs")
def hubs(p: PeticionHubs):
    """Lanza muchas preguntas y cuenta cuántas veces sale cada trozo en el top-k, en 3 variantes:
    original, espacio centrado (restar el vector medio) y sin los trozos tipo índice (secciones «Introducción»)."""
    t = time.perf_counter()
    datos = _datos()
    pts = datos["puntos"]
    x = _matriz("bge-m3")
    n = len(pts)
    ev = _evaluacion()
    preguntas = [e["pregunta"] for e in ev["dentro"]] + [e["pregunta"] for e in ev["fuera"]]
    aviso = None
    n_gen = 0
    if p.generadas:
        gen, aviso = _preguntas_generadas()
        gen = [g for g in gen if g not in preguntas]
        n_gen = len(gen)
        preguntas += gen
    ms_gen = _ms(t)
    t = time.perf_counter()
    q = _consultas(preguntas)
    ms_embed = _ms(t)
    indice = [i for i, pt in enumerate(pts) if pt["seccion"].strip().lower() in ("introducción", "introduccion")]
    media = x.mean(axis=0)
    variantes = {
        "original": (x, q, list(range(n))),
        "centrado": (_norm_filas(x - media), _norm_filas(q - media), list(range(n))),
        "sin_indice": (x, q, [i for i in range(n) if i not in indice]),
    }
    salida = {}
    n_dentro = len(ev["dentro"])
    for nombre, (mx, mq, activos) in variantes.items():
        act = np.array(activos)
        conteo = np.zeros(n, dtype=int)
        for v in mq:
            s = mx[act] @ v
            for i in act[_orden(s)[:p.k]]:
                conteo[int(i)] += 1
        hits = mrr = margen = 0.0
        for e, v in zip(ev["dentro"], mq[:n_dentro]):
            s = np.full(n, -np.inf)
            s[act] = mx[act] @ v
            rel = [r for r in e["relevantes"] if r in set(activos)]
            if not rel:
                continue
            h, rr = _hit_mrr(s, rel, p.k)
            hits += h
            mrr += rr
            mejor_bueno = max(s[r] for r in rel)
            mejor_malo = max(s[i] for i in activos if i not in rel)
            margen += mejor_bueno - mejor_malo
        esperado = p.k * len(preguntas) / len(activos)
        orden = _orden(conteo)
        salida[nombre] = {
            "conteo": {pts[i]["id"]: int(conteo[i]) for i in range(n)},
            "activos": len(activos), "esperado": _r(esperado, 2),
            "max": int(conteo.max()), "max_sobre_esperado": _r(conteo.max() / esperado, 2),
            "nunca": int(sum(1 for i in activos if conteo[i] == 0)),
            "top": [{"id": pts[int(i)]["id"], "veces": int(conteo[i]), "fuente": pts[int(i)]["fuente"], "seccion": pts[int(i)]["seccion"],
                     "es_indice": int(i) in indice} for i in orden[:5]],
            "hit": _r(hits / n_dentro, 3), "mrr": _r(mrr / n_dentro, 3), "margen": _r(margen / n_dentro, 4),
            "asimetria": _r(float(((conteo[act] - conteo[act].mean()) ** 3).mean() / (conteo[act].std() ** 3 or 1)), 2),
        }
    return {
        "k": p.k, "n_preguntas": len(preguntas), "n_evaluacion": len(preguntas) - n_gen, "n_generadas": n_gen,
        "ejemplos_generadas": preguntas[len(preguntas) - n_gen:][:12], "aviso": aviso,
        "indice": [pts[i]["id"] for i in indice], "variantes": salida,
        "tiempos": {"ms_generar": ms_gen, "ms_embed": ms_embed, "ms_contar": _ms(t)},
    }


# ==============================================================================================
# N5.21 · BM25 EN EL NAVEGADOR (k1, b) + variantes de tokenización
# ==============================================================================================
def _stats_pregunta(pregunta: str, bm, tokens_docs: list[list[str]], quitar_tildes: bool, quitar_vacias: bool) -> dict:
    toks = _tokens(pregunta, quitar_tildes, quitar_vacias)
    unicos = list(dict.fromkeys(toks))
    df = [sum(1 for d in tokens_docs if w in d) for w in unicos]
    tf = [[int(bm.doc_freqs[i].get(w, 0)) for w in unicos] for i in range(len(tokens_docs))]
    return {"tokens": toks, "terminos": [{"t": w, "idf": _r(bm.idf.get(w, 0.0) or 0.0, 6), "en_trozos": d} for w, d in zip(unicos, df)], "tf": tf}


class PeticionBM25(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=500)
    quitar_tildes: bool = True
    quitar_vacias: bool = False
    incluir_evaluacion: bool = True


@router.post("/bm25_stats")
def bm25_stats(p: PeticionBM25):
    """Frecuencias, IDF y largos para recalcular BM25 en el navegador con cualquier k1 y b.
    score(trozo) = Σ_palabras IDF · tf·(k1+1) / (tf + k1·(1 − b + b·largo/largo_medio))   (rank_bm25.BM25Okapi)."""
    t = time.perf_counter()
    datos = _datos()
    bm = _bm25(p.quitar_tildes, p.quitar_vacias)
    tokens_docs = [_tokens(pt["texto"], p.quitar_tildes, p.quitar_vacias) for pt in datos["puntos"]]
    salida = {
        "quitar_tildes": p.quitar_tildes, "quitar_vacias": p.quitar_vacias, "n": len(tokens_docs),
        "largos": [int(v) for v in bm.doc_len], "largo_medio": _r(bm.avgdl, 4), "epsilon": 0.25,
        "pregunta": {"texto": p.pregunta, **_stats_pregunta(p.pregunta, bm, tokens_docs, p.quitar_tildes, p.quitar_vacias)},
        # para comprobar en el navegador que su cuenta coincide con rank_bm25 (k1 = 1,5, b = 0,75)
        "verificacion": {"k1": 1.5, "b": 0.75, "scores": [_r(s, 6) for s in bm.get_scores(_tokens(p.pregunta, p.quitar_tildes, p.quitar_vacias))]},
    }
    if p.incluir_evaluacion:
        salida["evaluacion"] = [
            {"id": e["id"], "pregunta": e["pregunta"], "relevantes": e["relevantes"],
             **_stats_pregunta(e["pregunta"], bm, tokens_docs, p.quitar_tildes, p.quitar_vacias)}
            for e in _evaluacion()["dentro"]
        ]
    salida["ms"] = _ms(t)
    return salida


# ==============================================================================================
# N5.22 · ERRORES DE TIPEO
# ==============================================================================================
FILAS_TECLADO = ["qwertyuiop", "asdfghjklñ", "zxcvbnm"]


def _vecinas(c: str) -> str:
    for f, fila in enumerate(FILAS_TECLADO):
        j = fila.find(c)
        if j >= 0:
            v = fila[max(0, j - 1):j] + fila[j + 1:j + 2]
            for g in (f - 1, f + 1):
                if 0 <= g < len(FILAS_TECLADO):
                    v += FILAS_TECLADO[g][max(0, j - 1):j + 1]
            return v
    return "aeiou"


def _tipear(palabra: str, n: int, rnd: random.Random) -> tuple[str, list[str]]:
    w = palabra
    hechos = []
    for _ in range(n):
        for _intento in range(10):
            op = rnd.choice(["intercambio", "borrado", "duplicado", "tecla vecina"])
            i = rnd.randrange(1, len(w)) if len(w) > 1 else 0
            if op == "intercambio" and 1 <= i < len(w) - 1 and w[i] != w[i + 1]:
                nuevo = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == "borrado" and len(w) > 3:
                nuevo = w[:i] + w[i + 1:]
            elif op == "duplicado":
                nuevo = w[:i] + w[i] + w[i:]
            elif op == "tecla vecina":
                c = w[i].lower()
                opciones = [v for v in _vecinas(_quitar_tildes(c)) if v != c]
                if not opciones:
                    continue
                v = rnd.choice(opciones)
                nuevo = w[:i] + (v.upper() if w[i].isupper() else v) + w[i + 1:]
            else:
                continue
            if nuevo != w:
                w = nuevo
                hechos.append(op)
                break
    return w, hechos


def _con_tipeo(pregunta: str, errores: int, semilla: int) -> tuple[str, list[dict]]:
    """Mete `errores` cambios en cada palabra de 4 letras o más (sin números: los códigos como E-47 se respetan)."""
    rnd = random.Random(semilla)
    partes = re.split(r"(\W+)", pregunta)
    palabras = []
    salida = []
    for parte in partes:
        if errores and len(parte) >= 4 and parte.isalpha():
            nueva, hechos = _tipear(parte, errores, rnd)
            palabras.append({"original": parte, "nueva": nueva, "cambios": hechos})
            salida.append(nueva)
        else:
            salida.append(parte)
    return "".join(salida), palabras


class PeticionTipeo(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=500)
    errores: int = Field(1, ge=0, le=3)
    semilla: int = Field(1, ge=0, le=9999)


@router.post("/tipeo")
def tipeo(p: PeticionTipeo):
    """La misma pregunta con y sin errores de tipeo: posiciones de cada trozo en vectorial (bge-m3) y BM25."""
    t = time.perf_counter()
    datos = _datos()
    pts = datos["puntos"]
    x = _matriz("bge-m3")
    mala, palabras = _con_tipeo(p.pregunta, p.errores, p.semilla)
    qv = _consultas([p.pregunta, mala])
    sv = [x @ qv[0], x @ qv[1]]
    sb = [_bm25_scores(p.pregunta), _bm25_scores(mala)]
    pv = [_posiciones(s) for s in sv]
    pb = [_posiciones(s) for s in sb]
    bm = _bm25()
    toks_docs = [set(_tokens(pt["texto"])) for pt in pts]

    def vista(texto):
        return [{"palabra": w, "en_trozos": sum(1 for d in toks_docs if w in d), "idf": _r(bm.idf.get(w, 0.0) or 0.0, 3)}
                for w in dict.fromkeys(_tokens(texto))]

    trozos = [{"id": pt["id"], "fuente": pt["fuente"], "seccion": pt["seccion"],
               "vectorial": {"antes": int(pv[0][i]), "despues": int(pv[1][i]), "score_antes": _r(sv[0][i]), "score_despues": _r(sv[1][i])},
               "bm25": {"antes": int(pb[0][i]), "despues": int(pb[1][i]), "score_antes": _r(sb[0][i], 3), "score_despues": _r(sb[1][i], 3)}}
              for i, pt in enumerate(pts)]
    return {
        "pregunta": p.pregunta, "con_errores": mala, "errores": p.errores, "semilla": p.semilla, "palabras": palabras,
        "coseno_entre_preguntas": _r(float(qv[0] @ qv[1]), 4),
        "bm25_ve_antes": vista(p.pregunta), "bm25_ve_despues": vista(mala),
        "bm25_sin_coincidencias_despues": bool(np.max(sb[1]) <= 0),
        "trozos": trozos, "ms": _ms(t),
    }


@router.get("/tipeo_curva")
def tipeo_curva(semilla: int = 1, k: int = 5):
    """hit@k de las preguntas de evaluación con 0, 1, 2 y 3 errores por palabra: bge-m3 vs nomic vs BM25."""
    t = time.perf_counter()
    ev = _evaluacion()["dentro"]
    malas_por_n = {n: [_con_tipeo(e["pregunta"], n, semilla + j)[0] for j, e in enumerate(ev)] for n in range(4)}
    todas = [q for n in range(4) for q in malas_por_n[n]]
    mats = {}
    for modelo in ("bge-m3", "nomic-embed-text"):  # un modelo cada vez: Ollama no tiene que alternarlos en memoria
        mats[modelo] = _matriz(modelo)
        _consultas(todas, modelo)
    filas = []
    ejemplos = {}
    for errores in range(4):
        malas = malas_por_n[errores]
        ejemplos[errores] = malas[:3]
        fila = {"errores": errores}
        for modelo, mx in mats.items():
            qv = _consultas(malas, modelo)
            fila[modelo] = _r(np.mean([_hit_mrr(mx @ v, e["relevantes"], k)[0] for e, v in zip(ev, qv)]), 3)
        fila["bm25"] = _r(np.mean([_hit_mrr(_bm25_scores(q), e["relevantes"], k)[0] for e, q in zip(ev, malas)]), 3)
        filas.append(fila)
    return {"k": k, "semilla": semilla, "n_preguntas": len(ev), "filas": filas, "ejemplos": ejemplos, "ms": _ms(t)}


# ==============================================================================================
# N5.25 · FUSIÓN PONDERADA (α) vs RRF
# ==============================================================================================
def _normalizar_scores(s: np.ndarray, modo: str) -> np.ndarray:
    if modo == "minmax":
        r = s.max() - s.min()
        return (s - s.min()) / r if r > 0 else np.zeros_like(s)
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else np.zeros_like(s)


def _rrf(sv: np.ndarray, sb: np.ndarray, constante: int) -> np.ndarray:
    out = np.zeros(len(sv))
    for s in (sv, sb):
        for pos, i in enumerate(_orden(s)[:CANDIDATOS], start=1):
            out[i] += 1.0 / (constante + pos)
    return out


@router.get("/fusion_curva")
def fusion_curva(k: int = 3):
    """hit@k y MRR de la fusión ponderada α·vectorial + (1 − α)·BM25 (min-max o z-score) para α = 0..1,
    frente a RRF con constante 10, 60 y 200. Separado por tipo de pregunta (con código/número vs paráfrasis)."""
    t = time.perf_counter()
    ev = _evaluacion()["dentro"]
    x = _matriz("bge-m3")
    qv = _consultas([e["pregunta"] for e in ev])
    sv = [x @ v for v in qv]
    sb = [_bm25_scores(e["pregunta"]) for e in ev]
    tipo = ["codigo" if re.search(r"\d", e["pregunta"]) else "parafrasis" for e in ev]
    grupos = {"todas": list(range(len(ev))), "codigo": [i for i, tp in enumerate(tipo) if tp == "codigo"],
              "parafrasis": [i for i, tp in enumerate(tipo) if tp == "parafrasis"]}

    def medir(score_fn):
        res = {}
        for g, idx in grupos.items():
            hm = [_hit_mrr(score_fn(i), ev[i]["relevantes"], k) for i in idx]
            res[g] = {"hit": _r(np.mean([a for a, _ in hm]), 3) if hm else None, "mrr": _r(np.mean([b for _, b in hm]), 3) if hm else None}
        return res

    curvas = {}
    for modo in ("minmax", "zscore"):
        curvas[modo] = []
        for a10 in range(11):
            a = a10 / 10
            curvas[modo].append({"alfa": a, **medir(lambda i, a=a, modo=modo: a * _normalizar_scores(sv[i], modo) + (1 - a) * _normalizar_scores(sb[i], modo))})
    rrf = {str(c): medir(lambda i, c=c: _rrf(sv[i], sb[i], c)) for c in (10, 60, 200)}
    return {
        "k": k, "n_preguntas": len(ev), "n_codigo": len(grupos["codigo"]), "n_parafrasis": len(grupos["parafrasis"]),
        "preguntas_codigo": [ev[i]["pregunta"] for i in grupos["codigo"]],
        "curvas": curvas, "rrf": rrf, "candidatos_rrf": CANDIDATOS, "ms": _ms(t),
    }
