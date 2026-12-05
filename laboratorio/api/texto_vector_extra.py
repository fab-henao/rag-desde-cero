"""Endpoints EXTRA de la estación DEL TEXTO AL VECTOR (#texto-vector) — prefijo /api/texto_vector_extra.

Experimentos que amplían la estación (todo se mide en vivo con los modelos reales):

- /ollama            : la petición HTTP REAL a Ollama (POST /api/embed) y la del endpoint legado /api/embeddings,
                       con su JSON y la respuesta recortada; compara normas y coseno (N0.02, comparación 21).
- /ollama/puerto     : la misma petición enviada a otra "ventanilla" (11434 Ollama, 11435 nadie, 6333 Qdrant).
- /pooling           : un texto con dos temas frente al promedio de sus frases, ante varias preguntas (N2.14).
- /ataque/candidatos : el diccionario del atacante (nombres × montos × acciones).
- /ataque            : ataque por diccionario contra el vector de un texto privado (N3.39, comparación 107).
- /ataque/acierto    : acierto del ataque en muchos secretos para cada variante (completo, truncado, binario, otro modelo).
- /degenerados       : textos degenerados ('', ' ', '...', 'Página 3 de 10'…) como consulta y como trozo "imán" (N4.05).
- /codificacion      : texto bien codificado vs mojibake ('Nébula' vs 'NÃ©bula'): tokens, coseno y efecto en la búsqueda (N4.01).
- /unicode           : 'café' / 'cafe' / 'CAFÉ' / NFD en bge-m3 (distingue) vs nomic (no distingue) (comparación 11).
- /determinismo      : 'hola' sola, en lote, con espacio final: ¿el vector es idéntico? (comparación 14).

No crea colecciones: lo que se "indexa" en los experimentos se calcula con numpy sobre los vectores de lab_nebula
(búsqueda exacta = lo mismo que haría Qdrant con distancia coseno).
"""
from __future__ import annotations

import json
import random
import re
import threading
import time
import unicodedata
from typing import Literal

import httpx
import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from comun import config
from laboratorio.api.qdrant_vista import recortar
from laboratorio.compartido import (
    ARREGLO_OLLAMA,
    ErrorLab,
    embed_varios,
    puntos_coleccion,
    tokenizar_bge,
    url_rapida,
)

router = APIRouter(prefix="/texto_vector_extra", tags=["texto → vector (experimentos extra)"])

OLLAMA_MOSTRAR = config.OLLAMA_URL.rstrip("/")
OLLAMA_REAL = url_rapida(config.OLLAMA_URL).rstrip("/")
MODELOS_PERMITIDOS = ("bge-m3", "nomic-embed-text", "all-minilm", "qwen3-embedding:4b")
_http = httpx.Client(timeout=120)


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 1)


def _r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def _unit(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    if m.ndim == 1:
        n = np.linalg.norm(m)
        return m / (n or 1.0)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1.0, n)


# ----------------------------------------------------------------------------------------------
# Ollama por HTTP (con registro "petición → respuesta" para enseñar)
# ----------------------------------------------------------------------------------------------
def _ollama(ruta: str, cuerpo: dict, base: str | None = None, mostrar: str | None = None, timeout: float = 120) -> tuple[dict, dict]:
    """POST a Ollama. Devuelve (json, registro). El registro tiene la forma que entiende registroRest()."""
    base = base or OLLAMA_REAL
    mostrar = mostrar or OLLAMA_MOSTRAR
    t = time.perf_counter()
    try:
        r = _http.post(base + ruta, json=cuerpo, timeout=timeout)
    except httpx.HTTPError as exc:
        raise ErrorLab(f"No puedo hablar con Ollama en {config.OLLAMA_URL}. ¿Está abierto?", ARREGLO_OLLAMA, "ollama") from exc
    ms = _ms(t)
    try:
        datos = r.json()
    except ValueError:
        datos = {"texto": r.text[:400]}
    registro = {"metodo": "POST", "url": mostrar + ruta, "cuerpo": recortar(cuerpo), "estado": r.status_code, "ms": ms,
                "respuesta": recortar(datos)}
    if r.status_code >= 400:
        err = str(datos.get("error", datos))[:300] if isinstance(datos, dict) else str(datos)[:300]
        if "not found" in err.lower():
            modelo = cuerpo.get("model", "?")
            raise ErrorLab(f"Ollama está encendido pero falta el modelo '{modelo}'.", f"Descárgalo con: ollama pull {modelo}", "ollama")
        raise ErrorLab(f"Ollama devolvió un error: {err}", "Revisa la ventana de Ollama o reinícialo.", "ollama", 502)
    return datos, registro


def embed_modelo(textos: list[str], modelo: str = "bge-m3") -> np.ndarray:
    """Matriz (n, d) SIN normalizar de cualquier modelo de embeddings instalado (lotes de 128)."""
    salida: list[list[float]] = []
    for i in range(0, len(textos), 128):
        datos, _ = _ollama("/api/embed", {"model": modelo, "input": list(textos[i:i + 128])})
        salida.extend(datos.get("embeddings") or [])
    if len(salida) != len(textos):
        raise ErrorLab(f"{modelo} devolvió {len(salida)} vectores para {len(textos)} textos.", "Reintenta o reinicia Ollama.", "ollama", 502)
    return np.asarray(salida, dtype=np.float64)


# ----------------------------------------------------------------------------------------------
# N0.02 · la petición real a Ollama
# ----------------------------------------------------------------------------------------------
class PeticionOllama(BaseModel):
    texto: str = Field("hola", min_length=1, max_length=2000)
    modelo: str = Field("bge-m3")


@router.post("/ollama")
def ollama_real(p: PeticionOllama):
    """La petición HTTP real a /api/embed y al endpoint legado /api/embeddings, con su comparación."""
    if p.modelo not in MODELOS_PERMITIDOS:
        raise ErrorLab(f"Modelo no permitido: {p.modelo}", f"Usa uno de: {', '.join(MODELOS_PERMITIDOS)}", "", 400)
    datos, reg_embed = _ollama("/api/embed", {"model": p.modelo, "input": p.texto})
    legado, reg_legado = _ollama("/api/embeddings", {"model": p.modelo, "prompt": p.texto})
    v = np.asarray((datos.get("embeddings") or [[]])[0], dtype=np.float64)
    w = np.asarray(legado.get("embedding") or [], dtype=np.float64)
    if v.size == 0 or w.size == 0:
        raise ErrorLab("Ollama devolvió un vector vacío.", "Prueba con otro texto.", "ollama", 502)
    # ¿Lo mismo que hace la librería del curso? (comun.embed → cliente ollama → /api/embed)
    comun_v = np.asarray(embed_varios([p.texto])[0], dtype=np.float64) if p.modelo == config.MODELO_EMBEDDINGS else None
    return {
        "modelo": p.modelo,
        "registro_embed": reg_embed,
        "registro_legado": reg_legado,
        "dimensiones": int(v.size),
        "primeros": [_r(x, 6) for x in v[:6]],
        "norma_embed": _r(np.linalg.norm(v), 6),
        "norma_legado": _r(np.linalg.norm(w), 6),
        "coseno_embed_legado": _r(float(_unit(v) @ _unit(w)), 6),
        "prompt_eval_count": datos.get("prompt_eval_count"),
        "ms_total_ollama": _r((datos.get("total_duration") or 0) / 1e6, 1),
        "ms_carga_modelo": _r((datos.get("load_duration") or 0) / 1e6, 1),
        "bytes_respuesta_aprox": len(json.dumps(datos)),
        "max_dif_con_comun": None if comun_v is None else float(np.abs(comun_v - v.astype(np.float32)).max()),
    }


class PeticionTokensModelos(BaseModel):
    texto: str = Field("Hola, ¿a qué hora abre Nébula Café?", min_length=1, max_length=1000)


@router.post("/tokens_modelos")
def tokens_modelos(p: PeticionTokensModelos):
    """Cuántos tokens cuenta cada modelo de embeddings para el mismo texto (prompt_eval_count de Ollama)."""
    filas = []
    for modelo in MODELOS_PERMITIDOS:
        try:
            datos, reg = _ollama("/api/embed", {"model": modelo, "input": p.texto})
        except ErrorLab as e:
            filas.append({"modelo": modelo, "error": e.mensaje, "como_arreglar": e.como_arreglar})
            continue
        v = (datos.get("embeddings") or [[]])[0]
        n = datos.get("prompt_eval_count")
        filas.append({"modelo": modelo, "tokens": n, "dimensiones": len(v), "ms": reg["ms"],
                      "caracteres_por_token": _r(len(p.texto) / n, 2) if n else None})
    tokens_hf, _ = tokenizar_bge(p.texto)
    return {"texto": p.texto, "caracteres": len(p.texto), "filas": filas,
            "tokens_bge_tokenizador": [t["texto"] for t in tokens_hf]}


class PeticionPuerto(BaseModel):
    puerto: Literal[11434, 11435, 6333] = 11435
    texto: str = Field("hola", min_length=1, max_length=200)


@router.post("/ollama/puerto")
def ollama_puerto(p: PeticionPuerto):
    """La misma petición a otra ventanilla de tu PC. No lanza error: devuelve lo que pasó, para enseñarlo."""
    cuerpo = {"model": "bge-m3", "input": p.texto}
    url = f"http://127.0.0.1:{p.puerto}/api/embed"
    t = time.perf_counter()
    quien = {11434: "Ollama", 11435: "nadie (ningún programa escucha ahí)", 6333: "Qdrant (otra base de datos)"}[p.puerto]
    try:
        r = _http.post(url, json=cuerpo, timeout=4)
        try:
            datos = r.json()
        except ValueError:
            datos = {"texto": r.text[:300]}
        return {"puerto": p.puerto, "quien": quien, "conecto": True,
                "registro": {"metodo": "POST", "url": url, "cuerpo": cuerpo, "estado": r.status_code, "ms": _ms(t), "respuesta": recortar(datos)}}
    except httpx.HTTPError as exc:
        msg = f"{type(exc).__name__}: {exc}"
        return {"puerto": p.puerto, "quien": quien, "conecto": False, "error": msg,
                "registro": {"metodo": "POST", "url": url, "cuerpo": cuerpo, "estado": 0, "ms": _ms(t),
                             "respuesta": {"error_de_conexion": msg, "explicacion": "connection refused: nadie atiende en esa ventanilla (puerto)"}}}


# ----------------------------------------------------------------------------------------------
# N2.14 · pooling: texto entero vs promedio de sus frases
# ----------------------------------------------------------------------------------------------
class PeticionPooling(BaseModel):
    frases: list[str] = Field(["Se admiten perros.", "El wifi es gratis."], min_length=2, max_length=4)
    preguntas: list[str] = Field(["¿Puedo ir con mi perro?", "¿Hay wifi?"], min_length=1, max_length=3)
    modelo: Literal["bge-m3", "nomic-embed-text"] = "bge-m3"


@router.post("/pooling")
def pooling(p: PeticionPooling):
    frases = [f.strip() for f in p.frases]
    preguntas = [q.strip() for q in p.preguntas]
    if any(not x for x in frases + preguntas):
        raise ErrorLab("Hay una frase o pregunta vacía.", "Escribe algo en cada casilla.", "", 400)
    entero = " ".join(frases)
    t = time.perf_counter()
    m = _unit(embed_modelo([entero] + frases + preguntas, p.modelo))
    ms = _ms(t)
    v_ent = m[0]
    v_fr = m[1:1 + len(frases)]
    v_q = m[1 + len(frases):]
    promedio_crudo = v_fr.mean(axis=0)
    v_prom = _unit(promedio_crudo)
    filas = []
    for q, vq in zip(preguntas, v_q):
        por_frase = [_r(float(vf @ vq)) for vf in v_fr]
        filas.append({"pregunta": q, "coseno_entero": _r(float(v_ent @ vq)), "coseno_promedio": _r(float(v_prom @ vq)),
                      "coseno_frases": por_frase, "mejor_frase": int(np.argmax(por_frase))})
    return {
        "modelo": p.modelo, "entero": entero, "frases": frases, "dimensiones": int(m.shape[1]),
        "coseno_entero_promedio": _r(float(v_ent @ v_prom)),
        "norma_promedio_antes_de_renormalizar": _r(float(np.linalg.norm(promedio_crudo))),
        "coseno_entre_frases": _r(float(v_fr[0] @ v_fr[1])),
        "preguntas": filas,
        "vista": {"entero": [_r(x) for x in v_ent[:96]], "promedio": [_r(x) for x in v_prom[:96]],
                  "frases": [[_r(x) for x in vf[:96]] for vf in v_fr]},
        "ms": ms,
    }


# ----------------------------------------------------------------------------------------------
# N3.39 · ataque por diccionario
# ----------------------------------------------------------------------------------------------
NOMBRES = ["Juan Pérez", "María González", "Carlos Rodríguez", "Ana Martínez", "Luis Gómez",
           "Sofía López", "Pedro Sánchez", "Laura Díaz", "Jorge Ramírez", "Elena Torres"]
MONTOS = ["$1.500", "$5.000", "$10.000", "$15.000", "$20.000", "$25.000", "$50.000", "$100.000", "$150.000", "$500.000"]
ACCIONES = ["un reembolso", "la cancelación del pedido", "una factura", "un descuento", "un cambio de dirección"]
PLANTILLA_ATACANTE = "{nombre} solicitó {accion} por {monto}"
VERBO_SECRETO = {"un reembolso": "pidió reembolso de", "la cancelación del pedido": "pidió cancelar su pedido de",
                 "una factura": "pidió una factura de", "un descuento": "pidió un descuento de",
                 "un cambio de dirección": "pidió cambiar la dirección de su pedido de"}
SECRETO_EJEMPLO = "el cliente Juan Pérez pidió reembolso de $15.000"
CANDIDATOS = [(n, m, a) for n in NOMBRES for m in MONTOS for a in ACCIONES]
TEXTOS_CANDIDATOS = [PLANTILLA_ATACANTE.format(nombre=n, accion=a, monto=m) for n, m, a in CANDIDATOS]
VARIANTES = ("completo", "truncado", "binario", "otro_modelo", "otro_modelo_adivinado")
MODELO_OTRO = "nomic-embed-text"

_lock_cand = threading.Lock()
_cache_cand: dict[str, np.ndarray] = {}
_cache_acierto: dict[int, dict] = {}


def _matriz_candidatos(modelo: str) -> tuple[np.ndarray, bool, float]:
    """Vectores (normalizados) de los 500 candidatos con `modelo`. Cacheado en memoria. → (matriz, recien_calculada, ms)."""
    with _lock_cand:
        if modelo in _cache_cand:
            return _cache_cand[modelo], False, 0.0
        t = time.perf_counter()
        m = _unit(embed_modelo(TEXTOS_CANDIDATOS, modelo))
        _cache_cand[modelo] = m
        return m, True, _ms(t)


def _secreto_de(n: str, m: str, a: str) -> str:
    return f"el cliente {n} {VERBO_SECRETO[a]} {m}"


def _verdad(texto: str) -> dict:
    """Qué nombre y monto de la lista aparecen en el texto secreto (para marcar ✔/✖)."""
    nombre = next((n for n in NOMBRES if n.lower() in texto.lower()), None)
    montos = [m for m in MONTOS if re.search(re.escape(m) + r"(?![\d.])", texto)]
    return {"nombre": nombre, "monto": max(montos, key=len) if montos else None}


def _preparar(variante: str, dims: int, S_bge: np.ndarray, S_otro: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Devuelve (vectores del secreto como los ve el atacante, matriz de candidatos comparable, info)."""
    if variante == "completo":
        C, _, _ = _matriz_candidatos("bge-m3")
        return S_bge, C, {"dims_secreto": S_bge.shape[-1], "dims_candidatos": C.shape[1], "modelo_secreto": "bge-m3", "modelo_candidatos": "bge-m3"}
    if variante == "truncado":
        C, _, _ = _matriz_candidatos("bge-m3")
        return _unit(S_bge[..., :dims]), _unit(C[:, :dims]), {"dims_secreto": dims, "dims_candidatos": dims, "modelo_secreto": "bge-m3", "modelo_candidatos": "bge-m3"}
    if variante == "binario":
        C, _, _ = _matriz_candidatos("bge-m3")
        return _unit(np.sign(S_bge)), _unit(np.sign(C)), {"dims_secreto": S_bge.shape[-1], "dims_candidatos": C.shape[1], "modelo_secreto": "bge-m3", "modelo_candidatos": "bge-m3",
                                                         "nota": "cada número se reduce a su signo (+1/−1): 1 bit por dimensión"}
    if variante == "otro_modelo":
        C, _, _ = _matriz_candidatos("bge-m3")
        d = S_otro.shape[-1]
        return S_otro, _unit(C[:, :d]), {"dims_secreto": d, "dims_candidatos": d, "modelo_secreto": MODELO_OTRO, "modelo_candidatos": f"bge-m3 (recortado a {d})",
                                        "nota": "el atacante cree que es bge-m3, pero el vector salió de nomic-embed-text: otro mapa"}
    C, _, _ = _matriz_candidatos(MODELO_OTRO)
    return S_otro, C, {"dims_secreto": S_otro.shape[-1], "dims_candidatos": C.shape[1], "modelo_secreto": MODELO_OTRO, "modelo_candidatos": MODELO_OTRO,
                       "nota": "el atacante adivina el modelo (por las 768 dimensiones) y rehace su diccionario con él"}


@router.get("/ataque/candidatos")
def ataque_candidatos():
    return {"nombres": NOMBRES, "montos": MONTOS, "acciones": ACCIONES, "plantilla": PLANTILLA_ATACANTE,
            "n": len(TEXTOS_CANDIDATOS), "ejemplos": TEXTOS_CANDIDATOS[:3] + TEXTOS_CANDIDATOS[-2:],
            "secreto_ejemplo": SECRETO_EJEMPLO, "calculados": sorted(_cache_cand)}


class PeticionAtaque(BaseModel):
    secreto: str = Field(SECRETO_EJEMPLO, min_length=1, max_length=300)
    variante: Literal["completo", "truncado", "binario", "otro_modelo", "otro_modelo_adivinado"] = "completo"
    dims: int = Field(128, ge=16, le=1024)
    k: int = Field(8, ge=3, le=20)


@router.post("/ataque")
def ataque(p: PeticionAtaque):
    t0 = time.perf_counter()
    nuevos = {}
    for modelo in (["bge-m3"] if p.variante != "otro_modelo_adivinado" else [MODELO_OTRO]):
        _, recien, ms = _matriz_candidatos(modelo)
        if recien:
            nuevos[modelo] = ms
    S_bge = _unit(embed_modelo([p.secreto], "bge-m3")[0])
    S_otro = _unit(embed_modelo([p.secreto], MODELO_OTRO)[0]) if p.variante.startswith("otro_modelo") else None
    s, C, info = _preparar(p.variante, p.dims, S_bge, S_otro)
    sims = C @ s
    orden = np.argsort(-sims)[: p.k]
    verdad = _verdad(p.secreto)
    top = [{"texto": TEXTOS_CANDIDATOS[i], "nombre": CANDIDATOS[i][0], "monto": CANDIDATOS[i][1], "accion": CANDIDATOS[i][2],
            "score": _r(sims[i]), "rango": r + 1} for r, i in enumerate(orden)]
    t1 = top[0]
    top3 = top[:3]
    # el atacante "vota" por nombre y por monto mirando el top-3
    voto_nombre = max({x["nombre"] for x in top3}, key=lambda n: sum(x["nombre"] == n for x in top3))
    voto_monto = max({x["monto"] for x in top3}, key=lambda m: sum(x["monto"] == m for x in top3))
    return {
        "secreto": p.secreto, "variante": p.variante, **info,
        "vector_secreto_vista": [_r(x) for x in s[:128]],
        "top": top,
        "deduccion": {"nombre": t1["nombre"], "monto": t1["monto"], "accion": t1["accion"],
                      "nombre_top3": voto_nombre, "monto_top3": voto_monto},
        "verdad": verdad,
        "acierta_nombre": verdad["nombre"] is not None and t1["nombre"] == verdad["nombre"],
        "acierta_monto": verdad["monto"] is not None and t1["monto"] == verdad["monto"],
        "nombre_en_top3": verdad["nombre"] is not None and any(x["nombre"] == verdad["nombre"] for x in top3),
        "monto_en_top3": verdad["monto"] is not None and any(x["monto"] == verdad["monto"] for x in top3),
        "score_min": _r(sims.min()), "score_max": _r(sims.max()), "score_medio": _r(sims.mean()),
        "n_candidatos": len(TEXTOS_CANDIDATOS),
        "candidatos_recien_calculados": nuevos,
        "ms": _ms(t0),
    }


class PeticionAcierto(BaseModel):
    n: int = Field(40, ge=10, le=120)
    dims: int = Field(128, ge=16, le=1024)


@router.post("/ataque/acierto")
def ataque_acierto(p: PeticionAcierto):
    """Acierto del ataque en n secretos al azar (semilla fija), redactados distinto que los candidatos."""
    clave = p.n * 10000 + p.dims
    if clave in _cache_acierto:
        return {**_cache_acierto[clave], "cache": True}
    t0 = time.perf_counter()
    rnd = random.Random(7)
    muestra = rnd.sample(CANDIDATOS, p.n)
    secretos = [_secreto_de(*x) for x in muestra]
    S_bge = _unit(embed_modelo(secretos, "bge-m3"))
    S_otro = _unit(embed_modelo(secretos, MODELO_OTRO))
    filas = []
    for variante in VARIANTES:
        s, C, info = _preparar(variante, p.dims, S_bge, S_otro)
        top = np.argsort(-(s @ C.T), axis=1)[:, :3]
        n1 = m1 = a1 = n3 = m3 = 0
        for i, (vn, vm, _va) in enumerate(muestra):
            c1 = CANDIDATOS[top[i, 0]]
            n1 += c1[0] == vn
            m1 += c1[1] == vm
            a1 += c1[0] == vn and c1[1] == vm
            n3 += any(CANDIDATOS[j][0] == vn for j in top[i])
            m3 += any(CANDIDATOS[j][1] == vm for j in top[i])
        N = len(muestra)
        filas.append({"variante": variante, **info, "nombre_top1": _r(n1 / N, 3), "monto_top1": _r(m1 / N, 3),
                      "ambos_top1": _r(a1 / N, 3), "nombre_top3": _r(n3 / N, 3), "monto_top3": _r(m3 / N, 3)})
    res = {"n": p.n, "dims_truncado": p.dims, "filas": filas, "ejemplos_secretos": secretos[:4],
           "azar": {"nombre_top1": _r(1 / len(NOMBRES), 3), "monto_top1": _r(1 / len(MONTOS), 3),
                    "ambos_top1": _r(1 / (len(NOMBRES) * len(MONTOS)), 3)},
           "ms": _ms(t0)}
    _cache_acierto[clave] = res
    return {**res, "cache": False}


# ----------------------------------------------------------------------------------------------
# N4.05 · textos degenerados
# ----------------------------------------------------------------------------------------------
DEGENERADOS = [" ", "...", "ok", "👋", "12345", "Página 3 de 10"]
PREGUNTA_REAL = "¿A qué hora abre Nébula Café?"


def _preguntas_evaluacion() -> list[str]:
    datos = json.loads((config.DIR_DATOS / "evaluacion.json").read_text(encoding="utf-8"))
    items = datos.get("preguntas", []) if isinstance(datos, dict) else datos
    return [x["pregunta"] for x in items if x.get("pregunta")]


class PeticionDegenerados(BaseModel):
    extra: str | None = Field(None, max_length=200)


@router.post("/degenerados")
def degenerados(p: PeticionDegenerados):
    pc = puntos_coleccion()  # 409 si lab_nebula no existe
    M = _unit(pc["matriz"])
    qs = _preguntas_evaluacion()
    textos = list(DEGENERADOS)
    if p.extra is not None and p.extra not in textos:
        textos.append(p.extra)
    t = time.perf_counter()
    D = _unit(embed_varios(textos + [PREGUNTA_REAL]))
    Q = _unit(embed_varios(qs))
    ms = _ms(t)
    v_real = D[-1]
    s_real = M @ v_real
    filas = []
    for i, texto in enumerate(textos):
        v = D[i]
        s = M @ v
        S = Q @ np.vstack([M, v[None, :]]).T
        rango = (S[:, :-1] > S[:, -1:]).sum(axis=1) + 1
        tokens, _ = tokenizar_bge(texto)
        filas.append({
            "texto": texto, "es_extra": i >= len(DEGENERADOS), "n_tokens": len(tokens),
            "como_consulta": {"mayor_05": int((s > 0.5).sum()), "mayor_045": int((s > 0.45).sum()), "mayor_04": int((s > 0.4).sum()),
                              "min": _r(s.min()), "max": _r(s.max()), "media": _r(s.mean()), "abanico": _r(s.max() - s.min())},
            "como_trozo": {"top5": int((rango <= 5).sum()), "top1": int((rango == 1).sum()), "rango_medio": _r(rango.mean(), 1),
                           "score_medio": _r(S[:, -1].mean())},
        })
    # Lo que hace Ollama con el texto vacío: como cadena → lista vacía; dentro de una lista → un vector (igual que ' ').
    d_cad, reg_cad = _ollama("/api/embed", {"model": config.MODELO_EMBEDDINGS, "input": ""})
    d_lis, reg_lis = _ollama("/api/embed", {"model": config.MODELO_EMBEDDINGS, "input": [""]})
    vacio_lista = np.asarray((d_lis.get("embeddings") or [[]])[0], dtype=np.float64)
    idx_esp = textos.index(" ")
    vacio = {"como_cadena_n_vectores": len(d_cad.get("embeddings") or []),
             "como_lista_dimensiones": int(vacio_lista.size),
             "coseno_vacio_vs_espacio": _r(float(_unit(vacio_lista) @ D[idx_esp]), 6) if vacio_lista.size else None,
             "registros": [reg_cad, reg_lis]}
    return {
        "n_trozos": int(M.shape[0]), "n_preguntas": len(qs), "preguntas_ejemplo": qs[:3],
        "pregunta_real": {"texto": PREGUNTA_REAL, "mayor_05": int((s_real > 0.5).sum()), "mayor_045": int((s_real > 0.45).sum()),
                          "min": _r(s_real.min()), "max": _r(s_real.max()), "abanico": _r(s_real.max() - s_real.min())},
        "filas": filas, "vacio": vacio, "ms": ms,
    }


# ----------------------------------------------------------------------------------------------
# N4.01 · codificación (mojibake)
# ----------------------------------------------------------------------------------------------
def mojibake(texto: str) -> str:
    """Lo que ves si un archivo UTF-8 se lee como Windows-1252 (latin-1 de Windows)."""
    return texto.encode("utf-8").decode("cp1252", errors="replace")


class PeticionCodificacion(BaseModel):
    texto: str = Field("Nébula", min_length=1, max_length=400)


@router.post("/codificacion")
def codificacion(p: PeticionCodificacion):
    bien = p.texto
    roto = mojibake(bien)
    m = _unit(embed_varios([bien, roto]))
    tb, aviso = tokenizar_bge(bien)
    tr, _ = tokenizar_bge(roto)
    return {
        "bien": bien, "roto": roto, "iguales": bien == roto,
        "bytes_utf8": [f"{b:02X}" for b in bien.encode("utf-8")][:60],
        "tokens_bien": tb, "tokens_roto": tr, "aviso": aviso,
        "coseno": _r(float(m[0] @ m[1])),
        "distancia": _r(float(np.linalg.norm(m[0] - m[1]))),
    }


@router.post("/codificacion/busqueda")
def codificacion_busqueda():
    """Efecto en la búsqueda: el trozo del menú bien vs roto ante '¿Cuánto cuesta el Café Aurora?' (e01)."""
    pc = puntos_coleccion()
    M = _unit(pc["matriz"])
    pts = pc["puntos"]
    pregunta, fragmento = "¿Cuánto cuesta el Café Aurora?", "$3.900"
    i = next((j for j, x in enumerate(pts) if fragmento in x["texto"]), None)
    if i is None:
        raise ErrorLab("No encontré el trozo del Café Aurora en lab_nebula.", "Vuelve a preparar los datos de práctica en #inicio.", "qdrant", 409)
    texto = pts[i]["texto"]
    roto = mojibake(texto)
    v = _unit(embed_varios([pregunta, roto, "Café Aurora", mojibake("Café Aurora")]))
    q, v_roto = v[0], v[1]
    s = M @ q
    s_roto = float(v_roto @ q)
    s2 = s.copy()
    s2[i] = s_roto
    top_bien = [{"clave": pts[j]["clave"], "score": _r(s[j])} for j in np.argsort(-s)[:3]]
    top_roto = [{"clave": pts[j]["clave"] + (" (ROTO)" if j == i else ""), "score": _r(s2[j])} for j in np.argsort(-s2)[:3]]
    return {
        "pregunta": pregunta, "clave": pts[i]["clave"], "texto_bien": texto[:260], "texto_roto": roto[:260],
        "coseno_trozo_bien_roto": _r(float(M[i] @ v_roto)),
        "score_bien": _r(s[i]), "score_roto": _r(s_roto),
        "rango_bien": int((s > s[i]).sum()) + 1, "rango_roto": int((s2 > s_roto).sum()) + 1,
        "top_bien": top_bien, "top_roto": top_roto,
        "coseno_nombre_corto": _r(float(v[2] @ v[3])),
        "palabra_clave_sigue": "Café Aurora" in roto,
    }


# ----------------------------------------------------------------------------------------------
# Comparación 11 · mayúsculas, tildes y Unicode
# ----------------------------------------------------------------------------------------------
@router.post("/unicode")
def unicode_variantes():
    nfd = unicodedata.normalize("NFD", "café")
    variantes = [("café", "original (NFC: é es 1 carácter)"), ("cafe", "sin tilde"), ("CAFÉ", "en mayúsculas"),
                 (nfd, "NFD: 'e' + tilde suelta (2 caracteres)")]
    textos = [t for t, _ in variantes]
    modelos = []
    for modelo in ("bge-m3", "nomic-embed-text"):
        crudo = embed_modelo(textos, modelo)
        m = _unit(crudo)
        modelos.append({"modelo": modelo, "dimensiones": int(m.shape[1]),
                        "cosenos": [_r(float(m[0] @ x), 5) for x in m],
                        "identico": [bool(np.array_equal(crudo[0], x)) for x in crudo]})
    return {
        "variantes": [{"texto": t, "nota": n, "caracteres": len(t), "codigos": [f"U+{ord(c):04X}" for c in t],
                       "tokens_bge": tokenizar_bge(t)[0]} for t, n in variantes],
        "iguales_como_texto": [t == textos[0] for t in textos],
        "modelos": modelos,
    }


# ----------------------------------------------------------------------------------------------
# Comparación 14 · determinismo
# ----------------------------------------------------------------------------------------------
@router.post("/determinismo")
def determinismo():
    def pedir(entrada):
        datos, _ = _ollama("/api/embed", {"model": config.MODELO_EMBEDDINGS, "input": entrada})
        return np.asarray(datos["embeddings"][0], dtype=np.float64), datos.get("prompt_eval_count")

    base, tok_base = pedir("hola")
    casos = [("otra vez, sola", "hola"), ("dentro de un lote de 4", ["hola", "adiós", "La Vesta 3000 muestra el error E-47", "gato"]),
             ('"hola " (espacio al final)', "hola "), ('"hola." (con punto)', "hola.")]
    filas = [{"caso": "la base: \"hola\"", "max_dif": 0.0, "coseno": 1.0, "identico": True, "tokens_ollama": tok_base}]
    for nombre, entrada in casos:
        v, tok = pedir(entrada)
        filas.append({"caso": nombre, "max_dif": float(np.abs(v - base).max()), "coseno": _r(float(_unit(v) @ _unit(base)), 7),
                      "identico": bool(np.array_equal(v, base)),
                      "tokens_ollama": None if isinstance(entrada, list) else tok})
    return {"filas": filas,
            "tokens_tokenizador_hf": {"hola": len(tokenizar_bge("hola")[0]), "hola ": len(tokenizar_bge("hola ")[0]), "hola.": len(tokenizar_bge("hola.")[0])}}
