"""Experimentos extra de la estación #trocear (Cortar documentos).

    POST /api/trocear_extra/tokens            tokens (bge-m3) de cada texto → panel 3 «caracteres | tokens»
    POST /api/trocear_extra/tokens_modelos    tokens del MISMO texto según cada modelo de embeddings (Ollama)
    POST /api/trocear_extra/semantico         frases de un documento + coseno entre frases vecinas
                                              (el navegador corta según el percentil, al instante)
    POST /api/trocear_extra/dilucion          «Se admiten perros con correa» + 0..16 párrafos de relleno:
                                              coseno con la pregunta, una línea por modelo
    POST /api/trocear_extra/tabla             la tabla de precios de menu.md en 4 formatos y su score
    POST /api/trocear_extra/evaluar           hit@k y MRR sobre datos/evaluacion.json para cada configuración
                                              (tamaño × solapamiento × modelo): A/B del panel 5 y mapa de calor
    POST /api/trocear_extra/estrategias       torneo fijo / párrafos / párrafos+solape / markdown / semántico
    POST /api/trocear_extra/pequeno_a_grande  frases con parent_id en una colección temporal lab_trocear_*,
                                              se busca la frase y se entrega su sección padre
    POST /api/trocear_extra/responder         gemma3:4b responde con varios contextos (comparación)
    POST /api/trocear_extra/contexto_llm      (streaming SSE) gemma3:4b escribe el contexto de cada frase;
                                              compara crudo / encabezado fijo / contexto generado

Relevancia (la misma regla que el nivel 5): un trozo es relevante si viene de la MISMA fuente y contiene
LITERALMENTE el fragmento `debe_contener` de la pregunta.
Reglas del laboratorio: solo colecciones con prefijo lab_ (aquí lab_trocear_*), nunca toca lab_nebula.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from typing import Literal

import numpy as np
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from comun import config
from comun import llm as _llm
from comun.rag import construir_mensajes
from comun.texto import cargar_documentos, trocear, trocear_markdown

from laboratorio.api.trocear_rag import _lock_experimento
from laboratorio.compartido import (
    ErrorLab,
    cliente,
    cliente_ollama,
    con_ollama,
    con_qdrant,
    nombre_coleccion_lab,
    tokenizar_bge,
)

router = APIRouter(prefix="/trocear_extra", tags=["trocear (experimentos extra)"])

MODELOS_EMB = {"bge-m3": 1024, "nomic-embed-text": 768, "all-minilm": 384, "qwen3-embedding:4b": 2560}
ModeloEmb = Literal["bge-m3", "nomic-embed-text", "all-minilm", "qwen3-embedding:4b"]
PREFIJO_TEMPORAL = nombre_coleccion_lab("trocear_")
_lock_llm = threading.Lock()
_cache_emb: dict[tuple[str, str], np.ndarray] = {}
_cache_tok: dict[str, int] = {}
_cache_ctx: dict[tuple[str, str, int], dict] = {}
_MAX_CACHE = 20000


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 1)


def _r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def _documentos() -> list[dict]:
    return cargar_documentos(config.DIR_DOCUMENTOS)


def _doc(fuente: str) -> dict:
    docs = {d["fuente"]: d for d in _documentos()}
    if fuente not in docs:
        raise ErrorLab(f"No existe el documento '{fuente}'.", f"Elige uno de: {', '.join(sorted(docs))}", "", 404)
    return docs[fuente]


def _evaluacion() -> list[dict]:
    """Las preguntas DENTRO de dominio de datos/evaluacion.json (las que tienen fuente y debe_contener)."""
    try:
        datos = json.loads(config.ARCHIVO_EVALUACION.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ErrorLab("No pude leer datos/evaluacion.json.", "Comprueba que el archivo existe y es JSON válido.",
                       "", 500) from exc
    preguntas = datos.get("preguntas", []) if isinstance(datos, dict) else list(datos)
    return [p for p in preguntas if p.get("fuente") and p.get("debe_contener")]


def _relevante(trozo: dict, q: dict) -> bool:
    """Regla del nivel 5: misma fuente y contiene literalmente el fragmento."""
    return trozo["fuente"] == q["fuente"] and q["debe_contener"] in trozo["texto"]


# ----------------------------------------------------------------------------------------------
# Embeddings (con caché por modelo) y tokens
# ----------------------------------------------------------------------------------------------
def _embed(textos: list[str], modelo: str = "bge-m3", cache: bool = True) -> np.ndarray:
    """Matriz (n, dims) NORMALIZADA. Con caché en memoria por (modelo, texto)."""
    if modelo not in MODELOS_EMB:
        raise ErrorLab(f"Modelo desconocido: {modelo}", f"Usa uno de: {', '.join(MODELOS_EMB)}", "", 400)
    faltan = [t for t in dict.fromkeys(textos) if not cache or (modelo, t) not in _cache_emb]
    try:
        with con_ollama():
            for i in range(0, len(faltan), 32):
                grupo = faltan[i:i + 32]
                for t, v in zip(grupo, _llm.embed(grupo, modelo=modelo)):
                    v = np.asarray(v, dtype=np.float64)
                    n = np.linalg.norm(v)
                    _cache_emb[(modelo, t)] = v / n if n else v
    except ErrorLab as e:
        if "falta el modelo" in e.mensaje:
            raise ErrorLab(f"Ollama está encendido pero falta el modelo '{modelo}'.",
                           f"Descárgalo con: ollama pull {modelo}", "ollama") from e
        raise
    if len(_cache_emb) > _MAX_CACHE:
        for k in list(_cache_emb)[: len(_cache_emb) - _MAX_CACHE]:
            _cache_emb.pop(k, None)
    return np.array([_cache_emb[(modelo, t)] for t in textos])


def _tokens(texto: str) -> int:
    """Tokens del TEXTO según el tokenizador de bge-m3, sin contar <s> y </s>."""
    if texto not in _cache_tok:
        toks, _ = tokenizar_bge(texto)
        _cache_tok[texto] = sum(1 for t in toks if not t["especial"])
        if len(_cache_tok) > _MAX_CACHE:
            _cache_tok.pop(next(iter(_cache_tok)), None)
    return _cache_tok[texto]


def _aviso_tokens() -> str | None:
    _, aviso = tokenizar_bge("hola")
    return aviso


class PeticionTokens(BaseModel):
    textos: list[str] = Field(..., min_length=1, max_length=600)


@router.post("/tokens")
def tokens(p: PeticionTokens):
    """Cuántos tokens (bge-m3, sin <s></s>) tiene cada texto, y cuántos caracteres por token."""
    t = time.perf_counter()
    n = [_tokens(x) for x in p.textos]
    car = [len(x) for x in p.textos]
    total_t, total_c = sum(n), sum(car)
    aviso = _aviso_tokens()
    return {"tokens": n, "caracteres": car, "total_tokens": total_t, "total_caracteres": total_c,
            "caracteres_por_token": _r(total_c / total_t, 2) if total_t else 0,
            "tokenizador": "bge-m3 (XLM-RoBERTa, SentencePiece)", "respaldo": aviso is not None, "aviso": aviso,
            "ms": _ms(t)}


class PeticionTokensModelos(BaseModel):
    texto: str = Field(..., min_length=1, max_length=8000)


@router.post("/tokens_modelos")
def tokens_modelos(p: PeticionTokensModelos):
    """El mismo texto contado por cada modelo de embeddings (prompt_eval_count de Ollama, incluye especiales)."""
    salida = []
    for modelo, dims in MODELOS_EMB.items():
        t = time.perf_counter()
        try:
            with con_ollama():
                r = cliente_ollama().embed(model=modelo, input=[p.texto])
            n = int(getattr(r, "prompt_eval_count", 0) or 0)
            salida.append({"modelo": modelo, "dimensiones": dims, "tokens": n, "ok": True,
                           "caracteres_por_token": _r(len(p.texto) / n, 2) if n else None, "ms": _ms(t)})
        except ErrorLab as e:
            salida.append({"modelo": modelo, "dimensiones": dims, "tokens": None, "ok": False, "error": e.mensaje,
                           "como_arreglar": f"ollama pull {modelo}", "ms": _ms(t)})
    return {"caracteres": len(p.texto), "tokens_bge_sin_especiales": _tokens(p.texto), "modelos": salida}


# ----------------------------------------------------------------------------------------------
# Frases y secciones (para el troceado semántico, pequeño→grande y contexto por LLM)
# ----------------------------------------------------------------------------------------------
_RE_SEPARADOR = re.compile(r"(?<=[.!?])\s+(?=[\"'¿¡(*\-A-ZÁÉÍÓÚÑ0-9$])")


def frases_doc(texto: str, fuente: str, incluir_titulos: bool = True) -> tuple[list[dict], dict[str, dict], str]:
    """Divide un documento Markdown en frases con su posición exacta en el texto original.

    Devuelve (frases, secciones, titulo_doc):
      frases:    [{indice, texto, inicio, fin, seccion, parent_id, es_titulo}]
      secciones: {parent_id: {parent_id, seccion, encabezado, texto (encabezado + cuerpo completo)}}
    Cada línea es al menos una frase (las filas de una tabla y los ítems de una lista también);
    dentro de una línea se corta tras . ! ? seguidos de espacio y mayúscula, número, $ o ¿.
    """
    frases: list[dict] = []
    cuerpos: dict[str, list[str]] = {}
    orden_sec: list[str] = []
    titulo_doc = fuente
    ruta: list[str] = []
    pos = 0
    for linea in texto.splitlines(keepends=True):
        ini_linea = pos
        pos += len(linea)
        contenido = linea.rstrip("\r\n")
        if not contenido.strip():
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", contenido)
        seccion = " > ".join(ruta[1:]) or "Introducción"
        if m:
            nivel, titulo = len(m.group(1)), m.group(2).strip()
            if nivel == 1:
                titulo_doc = titulo
            ruta = ruta[: nivel - 1] + [titulo]
            seccion = " > ".join(ruta[1:]) or "Introducción"
            if incluir_titulos:
                frases.append({"texto": contenido.strip(), "inicio": ini_linea, "fin": ini_linea + len(contenido.rstrip()),
                               "seccion": seccion, "parent_id": f"{fuente}::{seccion}", "es_titulo": True})
            continue
        pid = f"{fuente}::{seccion}"
        if pid not in cuerpos:
            cuerpos[pid] = []
            orden_sec.append(pid)
        cuerpos[pid].append(contenido)
        if not re.search(r"[\wÁÉÍÓÚÑáéíóúñ]", contenido):  # separador de tabla |---|---|
            continue
        izq = len(contenido) - len(contenido.lstrip())
        cuerpo = contenido.strip()
        base = ini_linea + izq
        inicio = 0
        for sep in _RE_SEPARADOR.finditer(cuerpo):
            trozo = cuerpo[inicio:sep.start()]
            if trozo.strip():
                frases.append({"texto": trozo, "inicio": base + inicio, "fin": base + sep.start(),
                               "seccion": seccion, "parent_id": pid, "es_titulo": False})
            inicio = sep.end()
        if cuerpo[inicio:].strip():
            frases.append({"texto": cuerpo[inicio:], "inicio": base + inicio, "fin": base + len(cuerpo),
                           "seccion": seccion, "parent_id": pid, "es_titulo": False})
    for i, f in enumerate(frases):
        f["indice"] = i
    secciones = {}
    for pid in orden_sec:
        seccion = pid.split("::", 1)[1]
        encabezado = f"{titulo_doc} — {seccion}"
        secciones[pid] = {"parent_id": pid, "seccion": seccion, "encabezado": encabezado,
                          "texto": f"{encabezado}\n" + "\n".join(cuerpos[pid]).strip()}
    return frases, secciones, titulo_doc


def _percentil(valores: list[float], p: float) -> float:
    """Percentil con interpolación lineal (igual que numpy.percentile y que el navegador)."""
    return float(np.percentile(np.asarray(valores, dtype=np.float64), p)) if valores else 1.0


def cortes_semanticos(frases: list[dict], cos_vecinas: list[float], percentil: float) -> list[list[int]]:
    """Agrupa frases consecutivas: corta después de la frase i si coseno(i, i+1) <= percentil."""
    if not frases:
        return []
    umbral = _percentil(cos_vecinas, percentil)
    grupos, actual = [], [0]
    for i, c in enumerate(cos_vecinas):
        if c <= umbral:
            grupos.append(actual)
            actual = [i + 1]
        else:
            actual.append(i + 1)
    grupos.append(actual)
    return grupos


def _cos_vecinas(m: np.ndarray) -> list[float]:
    return [float(m[i] @ m[i + 1]) for i in range(len(m) - 1)]


class PeticionSemantico(BaseModel):
    fuente: str | None = None
    texto: str | None = Field(None, max_length=20000)
    modelo: ModeloEmb = "bge-m3"


@router.post("/semantico")
def semantico(p: PeticionSemantico):
    """Frases del documento y coseno entre cada par de frases vecinas (el corte se decide en el navegador)."""
    if p.texto and p.texto.strip():
        original, fuente = p.texto, "texto pegado"
    elif p.fuente:
        original, fuente = _doc(p.fuente)["texto"], p.fuente
    else:
        raise ErrorLab("Falta el documento.", "Envía 'fuente' (p. ej. menu.md) o 'texto'.", "", 400)
    frases, _, _ = frases_doc(original, fuente, incluir_titulos=True)
    if len(frases) < 2:
        raise ErrorLab("El texto tiene menos de dos frases: no hay nada que comparar.",
                       "Pega un texto más largo (varias frases o párrafos).", "", 400)
    if len(frases) > 600:
        raise ErrorLab("Demasiadas frases para este experimento (máx. 600).", "Usa un texto más corto.", "", 400)
    desde_cache = all((p.modelo, f["texto"]) in _cache_emb for f in frases)
    t = time.perf_counter()
    m = _embed([f["texto"] for f in frases], p.modelo)
    ms = _ms(t)
    cv = _cos_vecinas(m)
    return {"fuente": fuente, "modelo": p.modelo, "texto_original": original,
            "frases": [{k: f[k] for k in ("indice", "texto", "inicio", "fin", "seccion", "es_titulo")} for f in frases],
            "cos_vecinas": [_r(c) for c in cv], "n_frases": len(frases), "ms_embed": ms, "desde_cache": desde_cache,
            "percentiles": {str(q): _r(_percentil(cv, q)) for q in (10, 25, 50, 75, 90)}}


# ----------------------------------------------------------------------------------------------
# Dilución: un vector para un texto cada vez más largo
# ----------------------------------------------------------------------------------------------
def _parrafos_relleno() -> list[dict]:
    """Párrafos de los documentos que NO hablan de mascotas, alternando documentos para variar el tema."""
    por_doc: list[list[dict]] = []
    for d in _documentos():
        lista = []
        for bloque in re.split(r"\n\s*\n", d["texto"]):
            b = bloque.strip()
            if not b or b[0] in "#|>" or len(b) < 90:
                continue
            if re.search(r"perr|mascot|gato|animal|correa", b.lower()):
                continue
            lista.append({"fuente": d["fuente"], "texto": b})
        por_doc.append(lista)
    salida = []
    for i in range(max(len(x) for x in por_doc)):
        for lista in por_doc:
            if i < len(lista):
                salida.append(lista[i])
    return salida


class PeticionDilucion(BaseModel):
    base: str = Field("Se admiten perros con correa.", min_length=1, max_length=500)
    pregunta: str = Field("¿Puedo llevar mi perro?", min_length=1, max_length=500)
    rellenos: list[int] = Field([0, 1, 2, 4, 8, 16], min_length=1, max_length=10)
    modelos: list[ModeloEmb] = Field(["bge-m3", "nomic-embed-text", "all-minilm", "qwen3-embedding:4b"],
                                     min_length=1, max_length=4)
    posicion: Literal["inicio", "final"] = "inicio"


@router.post("/dilucion")
def dilucion(p: PeticionDilucion):
    relleno = _parrafos_relleno()
    ns = sorted({max(0, min(n, len(relleno))) for n in p.rellenos})
    textos = []
    for n in ns:
        partes = [x["texto"] for x in relleno[:n]]
        textos.append("\n\n".join([p.base] + partes if p.posicion == "inicio" else partes + [p.base]))
    series = []
    for modelo in p.modelos:
        t = time.perf_counter()
        try:
            m = _embed(textos + [p.pregunta, p.base], modelo)
        except ErrorLab as e:
            series.append({"modelo": modelo, "ok": False, "error": e.mensaje, "como_arreglar": e.como_arreglar})
            continue
        q = m[len(textos)]
        sims = m[: len(textos)] @ q
        # tokens que el modelo REALMENTE leyó (Ollama recorta en silencio lo que pasa de su ventana)
        leidos = []
        for tx in textos:
            try:
                with con_ollama():
                    r = cliente_ollama().embed(model=modelo, input=[tx])
                leidos.append(int(getattr(r, "prompt_eval_count", 0) or 0))
            except ErrorLab:
                leidos.append(None)
        series.append({"modelo": modelo, "ok": True, "dimensiones": int(m.shape[1]),
                       "cosenos": [_r(s) for s in sims], "tokens_leidos": leidos,
                       "caida": _r(sims[0] - sims[-1]), "ms": _ms(t)})
    return {"base": p.base, "pregunta": p.pregunta, "posicion": p.posicion, "rellenos": ns,
            "caracteres": [len(t) for t in textos], "tokens_bge": [_tokens(t) for t in textos],
            "parrafos": relleno[: max(ns)], "textos": textos, "series": series}


# ----------------------------------------------------------------------------------------------
# Tablas: la misma tabla en 4 formatos
# ----------------------------------------------------------------------------------------------
def _tabla_menu() -> tuple[str, str, list[str], list[list[str]], str]:
    """(título del documento, sección, columnas, filas, markdown original) de la primera tabla de menu.md."""
    doc = _doc("menu.md")["texto"]
    m = re.search(r"^##\s+(.+?)\s*\n\s*\n((?:\|.*\|\s*\n?)+)", doc, flags=re.M)
    if not m:
        raise ErrorLab("No encontré una tabla en menu.md.", "", "", 500)
    seccion, md = m.group(1).strip(), m.group(2).strip()
    lineas = [ln.strip() for ln in md.splitlines() if ln.strip()]
    celdas = [[c.strip() for c in ln.strip("|").split("|")] for ln in lineas]
    columnas = celdas[0]
    filas = [c for c in celdas[1:] if not all(re.fullmatch(r":?-+:?", x) for x in c)]
    titulo = re.search(r"^#\s+(.+)$", doc, flags=re.M).group(1).strip()
    return titulo, seccion, columnas, filas, md


class PeticionTabla(BaseModel):
    pregunta: str | None = Field(None, max_length=500)
    fila: int = Field(2, ge=0, le=50)


@router.post("/tabla")
def tabla(p: PeticionTabla):
    titulo, seccion, columnas, filas, md = _tabla_menu()
    fila = min(p.fila, len(filas) - 1)
    pregunta = p.pregunta or f"¿Cuánto cuesta un {filas[fila][0].lower()}?"
    plana = " ".join(columnas + [c for f in filas for c in f])
    frases = "\n".join(" · ".join(f"{col}: {val}" for col, val in zip(columnas, f)) + "." for f in filas)
    por_fila = [f"{titulo} — {seccion}\n" + " · ".join(f"{col}: {val}" for col, val in zip(columnas, f)) for f in filas]
    formatos = [
        {"id": "plana", "nombre": "Aplanada", "texto": plana,
         "explica": "Lo que deja un extractor de PDF: todas las celdas en fila, sin saber qué precio va con qué bebida."},
        {"id": "markdown", "nombre": "Markdown", "texto": md,
         "explica": "La tabla tal como está en menu.md: las barras | marcan las columnas."},
        {"id": "frases", "nombre": "Fila como frase", "texto": frases,
         "explica": "Cada fila escrita como «Columna: valor»: el precio queda pegado a su bebida."},
        {"id": "por_fila", "nombre": "Un trozo por fila + encabezado", "texto": por_fila[fila], "textos": por_fila,
         "explica": "Cada fila es un trozo propio con «Título — Sección» delante. Aquí se ve el trozo de la fila preguntada."},
    ]
    t = time.perf_counter()
    textos = [f["texto"] for f in formatos[:3]] + por_fila + [pregunta]
    m = _embed(textos)
    q = m[-1]
    sims = m[:-1] @ q
    for i, f in enumerate(formatos[:3]):
        f["score"] = _r(sims[i])
    s_filas = sims[3: 3 + len(por_fila)]
    formatos[3]["score"] = _r(s_filas[fila])
    formatos[3]["scores_filas"] = [_r(s) for s in s_filas]
    formatos[3]["rango_fila"] = int(1 + np.sum(s_filas > s_filas[fila]))
    for f in formatos:
        f["caracteres"] = len(f["texto"])
        f["tokens"] = _tokens(f["texto"])
        f["contiene_precio"] = filas[fila][1] in f["texto"]
    return {"pregunta": pregunta, "fila": fila, "columnas": columnas, "filas": filas, "titulo": titulo,
            "seccion": seccion, "formatos": formatos, "ms": _ms(t)}


# ----------------------------------------------------------------------------------------------
# Evaluar configuraciones con datos/evaluacion.json (A/B del panel 5 y mapa de calor)
# ----------------------------------------------------------------------------------------------
def _trozos_parrafos(tamano: int, solapamiento: int) -> list[dict]:
    """Los 6 documentos con comun.trocear (párrafos), SIN encabezado: solo cambia el tamaño/solape."""
    return [{"fuente": d["fuente"], "texto": t} for d in _documentos() for t in trocear(d["texto"], tamano, solapamiento)]


def _trozos_markdown(tamano: int, solapamiento: int) -> list[dict]:
    return [{"fuente": t["fuente"], "texto": t["texto"], "seccion": t["seccion"]}
            for d in _documentos() for t in trocear_markdown(d, tamano, solapamiento)]


def _trozos_fijo(tamano: int, solapamiento: int) -> list[dict]:
    salida = []
    paso = max(1, tamano - solapamiento)
    for d in _documentos():
        tx = d["texto"]
        i = 0
        while i < len(tx):
            fin = min(i + tamano, len(tx))
            salida.append({"fuente": d["fuente"], "texto": tx[i:fin], "inicio": i, "fin": fin})
            if fin >= len(tx):
                break
            i += paso
    return salida


def _evaluar_trozos(trozos: list[dict], modelo: str, k: int, k_contexto: int, preguntas: list[dict],
                    mq: np.ndarray | None = None) -> dict:
    """Busca cada pregunta (búsqueda exacta: matriz @ consulta) y mide hit@k, MRR@10 y tokens de contexto."""
    m = _embed([t["texto"] for t in trozos], modelo)
    if mq is None:
        mq = _embed([q["pregunta"] for q in preguntas], modelo)
    sims = mq @ m.T  # (preguntas, trozos)
    detalle = []
    tokens_ctx = []
    for qi, q in enumerate(preguntas):
        orden = np.argsort(-sims[qi], kind="stable")
        rango = next((pos for pos, i in enumerate(orden, start=1) if _relevante(trozos[int(i)], q)), None)
        hay_relevante = any(_relevante(t, q) for t in trozos)
        tokens_ctx.append(sum(_tokens(trozos[int(i)]["texto"]) for i in orden[:k_contexto]))
        top1 = trozos[int(orden[0])]
        detalle.append({"id": q["id"], "pregunta": q["pregunta"], "fuente": q["fuente"],
                        "debe_contener": q["debe_contener"], "rango": rango,
                        "hit": bool(rango and rango <= k), "rr": _r(1 / rango) if rango and rango <= 10 else 0.0,
                        "existe_trozo_relevante": hay_relevante,
                        "score_top1": _r(sims[qi][orden[0]]), "top1": top1["texto"][:220], "top1_fuente": top1["fuente"]})
    n = len(preguntas) or 1
    longitudes = [len(t["texto"]) for t in trozos] or [0]
    return {"n_trozos": len(trozos), "longitud_media": _r(sum(longitudes) / len(longitudes), 1),
            "hit": _r(sum(d["hit"] for d in detalle) / n, 3), "aciertos": sum(d["hit"] for d in detalle),
            "mrr": _r(sum(d["rr"] for d in detalle) / n, 3),
            "tokens_contexto": _r(sum(tokens_ctx) / n, 1), "preguntas": detalle,
            "sin_trozo_relevante": [d["id"] for d in detalle if not d["existe_trozo_relevante"]]}


class ConfigEval(BaseModel):
    tamano: int = Field(..., ge=50, le=3000)
    solapamiento: int = Field(0, ge=0, le=1000)


class PeticionEvaluar(BaseModel):
    configs: list[ConfigEval] = Field(..., min_length=1, max_length=30)
    k: int = Field(5, ge=1, le=10)
    k_contexto: int = Field(4, ge=1, le=10)
    modelo: ModeloEmb = "bge-m3"
    estrategia: Literal["parrafos", "markdown"] = "parrafos"


@router.post("/evaluar")
def evaluar(p: PeticionEvaluar):
    """Para cada configuración: trocea los 6 documentos, embebe, busca las preguntas de evaluacion.json
    y mide hit@k, MRR@10, número de trozos y tokens de contexto con k_contexto trozos."""
    for c in p.configs:
        if c.solapamiento >= c.tamano:
            raise ErrorLab(f"Solapamiento {c.solapamiento} ≥ tamaño {c.tamano}.",
                           "El solapamiento debe ser menor que el tamaño del trozo.", "", 400)
    preguntas = _evaluacion()
    t0 = time.perf_counter()
    mq = _embed([q["pregunta"] for q in preguntas], p.modelo)
    trocear_fn = _trozos_parrafos if p.estrategia == "parrafos" else _trozos_markdown
    celdas = []
    for c in p.configs:
        t = time.perf_counter()
        r = _evaluar_trozos(trocear_fn(c.tamano, c.solapamiento), p.modelo, p.k, p.k_contexto, preguntas, mq)
        r.update({"tamano": c.tamano, "solapamiento": c.solapamiento, "ms": _ms(t)})
        celdas.append(r)
    return {"modelo": p.modelo, "estrategia": p.estrategia, "k": p.k, "k_contexto": p.k_contexto,
            "n_preguntas": len(preguntas), "celdas": celdas, "ms_total": _ms(t0),
            "busqueda": "exacta (matriz @ consulta con numpy; mismo top-k que Qdrant con distancia coseno)"}


# ----------------------------------------------------------------------------------------------
# Torneo de estrategias
# ----------------------------------------------------------------------------------------------
def _parte_palabra(original: str, fin: int) -> bool:
    return 0 < fin < len(original) and original[fin - 1].isalnum() and original[fin].isalnum()


def _trozos_semanticos(percentil: float, modelo: str) -> tuple[list[dict], float]:
    """Corte semántico de los 6 documentos. Devuelve (trozos, ms de embeber las frases SIN caché)."""
    salida, ms = [], 0.0
    for d in _documentos():
        frases, _, _ = frases_doc(d["texto"], d["fuente"], incluir_titulos=True)
        t = time.perf_counter()
        m = _embed([f["texto"] for f in frases], modelo, cache=False)
        ms += _ms(t)
        for g in cortes_semanticos(frases, _cos_vecinas(m), percentil):
            ini, fin = frases[g[0]]["inicio"], frases[g[-1]]["fin"]
            salida.append({"fuente": d["fuente"], "texto": d["texto"][ini:fin], "inicio": ini, "fin": fin})
    return salida, ms


class PeticionEstrategias(BaseModel):
    tamano: int = Field(600, ge=100, le=3000)
    solapamiento: int = Field(100, ge=0, le=1000)
    percentil: float = Field(25, ge=1, le=99)
    k: int = Field(3, ge=1, le=10)


@router.post("/estrategias")
def estrategias(p: PeticionEstrategias):
    if p.solapamiento >= p.tamano:
        raise ErrorLab("El solapamiento debe ser menor que el tamaño.", "", "", 400)
    preguntas = _evaluacion()
    docs = {d["fuente"]: d["texto"] for d in _documentos()}
    mq = _embed([q["pregunta"] for q in preguntas])
    N, S = p.tamano, p.solapamiento
    candidatas = [
        ("fijo", f"FIJO {N}", "Ventanas ciegas de N caracteres, sin solapamiento.", lambda: _trozos_fijo(N, 0)),
        ("parrafos", f"PÁRRAFOS {N}", "Junta párrafos enteros, sin solapamiento.", lambda: _trozos_parrafos(N, 0)),
        ("solape", f"PÁRRAFOS {N} + SOLAPE {S}", "Párrafos y repite el final del trozo anterior.",
         lambda: _trozos_parrafos(N, S)),
        ("markdown", f"MARKDOWN {N}/{S}", "Respeta secciones y antepone «Título — Sección».",
         lambda: _trozos_markdown(N, S)),
        ("semantico", f"SEMÁNTICO p{int(p.percentil)}", "Corta donde el coseno entre frases vecinas cae.", None),
    ]
    salida = []
    for clave, nombre, explica, fn in candidatas:
        t = time.perf_counter()
        ms_frases = 0.0
        if clave == "semantico":
            trozos, ms_frases = _trozos_semanticos(p.percentil, "bge-m3")
            ms_trocear = _ms(t)
        else:
            trozos = fn()
            ms_trocear = _ms(t)
        t = time.perf_counter()
        _embed([x["texto"] for x in trozos], cache=False)  # medir el costo real de embeber (sin caché)
        ms_embed = _ms(t)
        r = _evaluar_trozos(trozos, "bge-m3", p.k, 4, preguntas, mq)
        partidas = 0
        for x in trozos:
            original = docs[x["fuente"]]
            fin = x.get("fin")
            if fin is None:
                cuerpo = x["texto"].split("\n", 1)[1] if clave == "markdown" and "\n" in x["texto"] else x["texto"]
                i = original.find(cuerpo)
                fin = i + len(cuerpo) if i >= 0 else -1
            partidas += _parte_palabra(original, fin)
        r.pop("preguntas_detalle", None)
        salida.append({"clave": clave, "nombre": nombre, "explica": explica, "n_trozos": r["n_trozos"],
                       "longitud_media": r["longitud_media"], "hit": r["hit"], "aciertos": r["aciertos"],
                       "mrr": r["mrr"], "palabras_partidas": partidas,
                       "respuestas_partidas": r["sin_trozo_relevante"], "tokens_contexto": r["tokens_contexto"],
                       "ms_trocear": ms_trocear, "ms_frases": ms_frases, "ms_embed": ms_embed,
                       "ms_ingesta": _r(ms_trocear + ms_embed, 1),
                       "preguntas": [{"id": d["id"], "rango": d["rango"], "hit": d["hit"]} for d in r["preguntas"]]})
    return {"k": p.k, "n_preguntas": len(preguntas), "estrategias": salida,
            "preguntas": [{"id": q["id"], "pregunta": q["pregunta"], "fuente": q["fuente"]} for q in preguntas]}


# ----------------------------------------------------------------------------------------------
# De pequeño a grande: se buscan frases (payload parent_id) y se entrega su sección padre
# ----------------------------------------------------------------------------------------------
def _limpiar_temporales() -> list[str]:
    borradas = []
    with con_qdrant():
        qc = cliente()
        for c in qc.get_collections().collections:
            if c.name.startswith(PREFIJO_TEMPORAL):
                qc.delete_collection(c.name)
                borradas.append(c.name)
    return borradas


class PeticionPequenoGrande(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=1000)
    debe_contener: str | None = Field(None, max_length=300)
    fuente: str | None = None
    k: int = Field(5, ge=1, le=10)


@router.post("/pequeno_a_grande")
def pequeno_a_grande(p: PeticionPequenoGrande):
    from qdrant_client.models import Distance, PointStruct, VectorParams

    docs = _documentos()
    hijos: list[dict] = []
    padres: dict[str, dict] = {}
    for d in docs:
        frases, secciones, _ = frases_doc(d["texto"], d["fuente"], incluir_titulos=False)
        for f in frases:
            hijos.append({"fuente": d["fuente"], "texto": f["texto"], "seccion": f["seccion"], "parent_id": f["parent_id"]})
        for pid, s in secciones.items():
            padres[pid] = {**s, "fuente": d["fuente"]}
    trozos600 = _trozos_markdown(600, 100)
    preguntas = _evaluacion()
    t = time.perf_counter()
    mh = _embed([h_["texto"] for h_ in hijos])
    m6 = _embed([x["texto"] for x in trozos600])
    textos_q = [q["pregunta"] for q in preguntas] + [p.pregunta]
    mq = _embed(textos_q)
    ms_embed = _ms(t)
    k = p.k
    coleccion = nombre_coleccion_lab(f"trocear_frases_{uuid.uuid4().hex[:8]}")
    resultados_q: list[list] = []
    tiempos: dict[str, float] = {}
    borrada = False
    with _lock_experimento:  # el mismo candado que /api/trocear_rag (comparten el prefijo lab_trocear_)
        restos = _limpiar_temporales()
        try:
            with con_qdrant():
                qc = cliente()
                t = time.perf_counter()
                qc.create_collection(coleccion, vectors_config=VectorParams(size=int(mh.shape[1]), distance=Distance.COSINE))
                qc.upsert(coleccion, points=[PointStruct(id=i, vector=v.tolist(), payload=h_)
                                             for i, (h_, v) in enumerate(zip(hijos, mh))], wait=True)
                tiempos["ms_indexar"] = _ms(t)
                t = time.perf_counter()
                for v in mq:
                    r = qc.query_points(coleccion, query=v.tolist(), limit=k, with_payload=True)
                    resultados_q.append([(int(pt.id), float(pt.score)) for pt in r.points])
                tiempos["ms_buscar"] = _ms(t)
        finally:
            t = time.perf_counter()
            try:
                with con_qdrant():
                    cliente().delete_collection(coleccion)
                borrada = True
            except ErrorLab:
                borrada = False
            tiempos["ms_borrar"] = _ms(t)

    def contexto_modos(qi: int) -> dict:
        top_h = resultados_q[qi]
        frases_top = [{**hijos[i], "score": _r(s)} for i, s in top_h]
        pids = list(dict.fromkeys(hijos[i]["parent_id"] for i, _ in top_h))
        padres_top = []
        for pid in pids:
            pa = padres[pid]
            marcas = []
            for f in frases_top:
                if f["parent_id"] == pid:
                    j = pa["texto"].find(f["texto"])
                    if j >= 0:
                        marcas.append({"inicio": j, "fin": j + len(f["texto"]), "score": f["score"]})
            padres_top.append({**pa, "marcas": marcas})
        s6 = m6 @ mq[qi]
        orden6 = np.argsort(-s6, kind="stable")[:k]
        t600 = [{**trozos600[int(i)], "score": _r(s6[int(i)])} for i in orden6]
        return {"trozos600": t600, "frases": frases_top, "padres": padres_top}

    def medir(lista: list[dict], q: dict) -> tuple[bool, float, int]:
        rango = next((pos for pos, x in enumerate(lista, start=1) if _relevante(x, q)), None)
        return bool(rango), (1 / rango if rango else 0.0), sum(_tokens(x["texto"]) for x in lista)

    modos = {"trozos600": "Trozos de 600", "frases": "Frases sueltas", "padres": "Frase → sección padre"}
    agregados = {m_: {"hit": 0, "rr": 0.0, "tokens": 0} for m_ in modos}
    detalle = []
    for qi, q in enumerate(preguntas):
        c = contexto_modos(qi)
        fila = {"id": q["id"], "pregunta": q["pregunta"], "debe_contener": q["debe_contener"]}
        for m_ in modos:
            hit, rr, tok = medir(c[m_], q)
            agregados[m_]["hit"] += hit
            agregados[m_]["rr"] += rr
            agregados[m_]["tokens"] += tok
            fila[m_] = {"hit": hit, "rr": _r(rr, 3), "tokens": tok}
        detalle.append(fila)
    n = len(preguntas) or 1
    resumen = [{"modo": m_, "nombre": nombre, "hit": _r(agregados[m_]["hit"] / n, 3), "aciertos": agregados[m_]["hit"],
                "mrr": _r(agregados[m_]["rr"] / n, 3), "tokens_medios": _r(agregados[m_]["tokens"] / n, 1)}
               for m_, nombre in modos.items()]
    actual = contexto_modos(len(preguntas))
    q_actual = {"fuente": p.fuente, "debe_contener": p.debe_contener} if p.fuente and p.debe_contener else None
    for m_ in modos:
        for x in actual[m_]:
            x["relevante"] = _relevante(x, q_actual) if q_actual else None
    return {"pregunta": p.pregunta, "k": k, "coleccion": coleccion, "coleccion_borrada": borrada,
            "temporales_previas_borradas": restos, "n_frases": len(hijos), "n_padres": len(padres),
            "n_trozos600": len(trozos600), "ms_embed": ms_embed, "tiempos": tiempos,
            "ejemplo_payload": {"texto": hijos[0]["texto"], "fuente": hijos[0]["fuente"], "seccion": hijos[0]["seccion"],
                                "parent_id": hijos[0]["parent_id"]},
            "actual": {m_: actual[m_] for m_ in modos}, "tokens_actual": {m_: sum(_tokens(x["texto"]) for x in actual[m_]) for m_ in modos},
            "resumen": resumen, "preguntas": detalle, "n_preguntas": len(preguntas)}


class PeticionResponder(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=1000)
    contextos: dict[str, list[dict]] = Field(..., min_length=1, max_length=4)


@router.post("/responder")
def responder(p: PeticionResponder):
    """gemma3:4b responde la MISMA pregunta con cada contexto (mismo prompt de sistema que /api/rag)."""
    salida = {}
    with _lock_llm:
        for nombre, trozos in p.contextos.items():
            trozos = [{"fuente": t.get("fuente", "?"), "seccion": t.get("seccion", ""), "texto": str(t.get("texto", ""))[:4000]}
                      for t in trozos[:8]]
            mensajes = construir_mensajes(p.pregunta, trozos)
            t = time.perf_counter()
            with con_ollama():
                r = cliente_ollama().chat(model=config.MODELO_LLM, messages=mensajes, options={"temperature": 0})
            salida[nombre] = {"respuesta": r.message.content.strip(), "ms": _ms(t),
                              "tokens_prompt": int(r.prompt_eval_count or 0), "tokens_generados": int(r.eval_count or 0)}
    return {"pregunta": p.pregunta, "modelo": config.MODELO_LLM, "respuestas": salida}


# ----------------------------------------------------------------------------------------------
# Recuperación contextual: gemma3:4b escribe el contexto de cada frase (SSE)
# ----------------------------------------------------------------------------------------------
PROMPT_CONTEXTO = """<documento>
{documento}
</documento>
El fragmento marcado entre <<< y >>> es este:
<fragmento>
{fragmento}
</fragmento>
Escribe una o dos frases breves, en español, que sitúen este fragmento dentro del documento (de qué producto, sección o tema habla, según el texto que lo rodea) para mejorar su búsqueda. Responde solo con esas frases."""


def _generar_contexto(doc: str, fuente: str, f: dict) -> dict:
    clave = (fuente, f["texto"], f["inicio"])
    if clave in _cache_ctx:
        return {**_cache_ctx[clave], "cache": True}
    marcado = doc[: f["inicio"]] + "<<<" + doc[f["inicio"]:f["fin"]] + ">>>" + doc[f["fin"]:]
    prompt = PROMPT_CONTEXTO.format(documento=marcado, fragmento=f["texto"])
    t = time.perf_counter()
    with con_ollama():
        r = cliente_ollama().chat(model=config.MODELO_LLM, messages=[{"role": "user", "content": prompt}],
                                  options={"temperature": 0, "num_predict": 90})
    datos = {"contexto": re.sub(r"\s+", " ", r.message.content).strip(), "ms": _ms(t),
             "tokens_prompt": int(r.prompt_eval_count or 0), "tokens_generados": int(r.eval_count or 0)}
    _cache_ctx[clave] = datos
    return {**datos, "cache": False}


class PeticionContextoLLM(BaseModel):
    fuente: str = "menu.md"
    pregunta: str = Field("¿Cuánto cuesta el Café Aurora?", min_length=1, max_length=1000)
    debe_contener: str | None = Field("$3.900", max_length=300)


def _rangos(m: np.ndarray, q: np.ndarray, relevantes: list[bool]) -> tuple[np.ndarray, int | None]:
    s = m @ q
    orden = np.argsort(-s, kind="stable")
    rango = next((pos for pos, i in enumerate(orden, start=1) if relevantes[int(i)]), None)
    return s, rango


@router.post("/contexto_llm")
def contexto_llm(p: PeticionContextoLLM):
    doc = _doc(p.fuente)["texto"]
    frases, _, titulo = frases_doc(doc, p.fuente, incluir_titulos=False)
    if not frases:
        raise ErrorLab("Ese documento no tiene frases.", "", "", 400)
    if len(frases) > 80:
        raise ErrorLab("Documento demasiado largo para generar un contexto por frase aquí (máx. 80).", "", "", 400)
    preguntas_doc = [q for q in _evaluacion() if q["fuente"] == p.fuente]

    def ev(datos: dict) -> str:
        return f"data: {json.dumps(datos, ensure_ascii=False)}\n\n"

    def generar():
        en_cache = sum(1 for f in frases if (p.fuente, f["texto"], f["inicio"]) in _cache_ctx)
        yield ev({"paso": "inicio", "n": len(frases), "en_cache": en_cache, "modelo": config.MODELO_LLM,
                  "titulo": titulo, "fuente": p.fuente})
        contextos = []
        try:
            with _lock_llm:
                for f in frases:
                    c = _generar_contexto(doc, p.fuente, f)
                    contextos.append(c)
                    yield ev({"paso": "contexto", "i": f["indice"], "frase": f["texto"], "seccion": f["seccion"], **c})
            t = time.perf_counter()
            variantes = {
                "crudo": [f["texto"] for f in frases],
                "encabezado": [f"{titulo} — {f['seccion']}\n{f['texto']}" for f in frases],
                "llm": [f"{c['contexto']}\n{f['texto']}" for f, c in zip(frases, contextos)],
            }
            mats = {k_: _embed(v) for k_, v in variantes.items()}
            ms_embed = _ms(t)
            mq = _embed([p.pregunta] + [q["pregunta"] for q in preguntas_doc])
            relev = [bool(p.debe_contener) and p.debe_contener in f["texto"] for f in frases]
            objetivo = next((i for i, x in enumerate(relev) if x), None)
            res = {}
            for k_, m in mats.items():
                s, rango = _rangos(m, mq[0], relev)
                orden = np.argsort(-s, kind="stable")[:5]
                metr = []
                for qi, q in enumerate(preguntas_doc, start=1):
                    rel_q = [q["debe_contener"] in f["texto"] for f in frases]
                    _, rq = _rangos(m, mq[qi], rel_q)
                    metr.append({"id": q["id"], "pregunta": q["pregunta"], "rango": rq,
                                 "hit": bool(rq and rq <= 5), "rr": _r(1 / rq) if rq and rq <= 10 else 0.0})
                nq = len(metr) or 1
                res[k_] = {"texto_objetivo": variantes[k_][objetivo] if objetivo is not None else None,
                           "score_objetivo": _r(s[objetivo]) if objetivo is not None else None,
                           "rango_objetivo": rango,
                           "top": [{"i": int(i), "texto": variantes[k_][int(i)], "score": _r(s[int(i)]),
                                    "relevante": relev[int(i)]} for i in orden],
                           "hit5": _r(sum(x["hit"] for x in metr) / nq, 3), "mrr": _r(sum(x["rr"] for x in metr) / nq, 3),
                           "preguntas": metr}
            costo = {"llamadas": len(contextos),
                     "segundos_llm": _r(sum(c["ms"] for c in contextos) / 1000, 1),
                     "tokens_prompt": sum(c["tokens_prompt"] for c in contextos),
                     "tokens_generados": sum(c["tokens_generados"] for c in contextos),
                     "ms_embed_3_variantes": ms_embed, "desde_cache": sum(1 for c in contextos if c["cache"])}
            yield ev({"paso": "fin", "n": len(frases), "objetivo": objetivo,
                      "frase_objetivo": frases[objetivo]["texto"] if objetivo is not None else None,
                      "seccion_objetivo": frases[objetivo]["seccion"] if objetivo is not None else None,
                      "contexto_objetivo": contextos[objetivo]["contexto"] if objetivo is not None else None,
                      "variantes": res, "costo": costo, "n_preguntas_doc": len(preguntas_doc)})
        except ErrorLab as e:
            yield ev({"paso": "error", **e.a_dict()})
        except Exception as e:  # noqa: BLE001
            yield ev({"paso": "error", "error": f"Falló el experimento: {e}", "como_arreglar": "Revisa la consola del servidor."})

    return StreamingResponse(generar(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
