"""Endpoints comunes del laboratorio (todas las estaciones los usan). Ver laboratorio/CONTRATO.md."""
from __future__ import annotations

import json
import re
import time
from typing import Literal

import httpx
import numpy as np
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from comun import config
from comun.base_vectorial import fusion_rrf
from comun.rag import SISTEMA_RAG, construir_mensajes
from comun.texto import cargar_documentos, tokenizar, trocear, trocear_markdown

from laboratorio.compartido import (
    ARREGLO_OLLAMA,
    ARREGLO_QDRANT,
    COLECCION_LAB,
    ErrorLab,
    cliente,
    cliente_ollama,
    con_ollama,
    con_qdrant,
    contar_tokens,
    embed_uno,
    embed_varios,
    estado_tokenizer,
    estadisticas_vector,
    leer_glosario,
    preparar_coleccion,
    proyectar_vector,
    puntos_coleccion,
    tokenizar_bge,
    url_rapida,
)

router = APIRouter(tags=["núcleo"])

SISTEMA_SIN_RAG = "Eres el asistente interno de Nébula Café. Responde en español, en pocas frases."
CANDIDATOS_HIBRIDO = 20  # igual que comun.buscar_hibrido


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 1)


def _r(x: float, n: int = 6) -> float:
    return round(float(x), n)


# ----------------------------------------------------------------------------------------------
# Estado
# ----------------------------------------------------------------------------------------------
def _nombre_base(m: str) -> str:
    return m.split(":")[0] if m.endswith(":latest") else m


@router.get("/estado")
def estado():
    """Estado de Ollama y Qdrant, modelos y colecciones. Nunca falla: informa de cada problema."""
    servicios: dict = {}
    instalados: list[str] = []
    t = time.perf_counter()
    try:
        r = httpx.get(f"{url_rapida(config.OLLAMA_URL)}/api/tags", timeout=2.5)
        r.raise_for_status()
        instalados = [m["name"] for m in r.json().get("models", [])]
        servicios["ollama"] = {"ok": True, "ms": _ms(t), "mensaje": f"Ollama responde ({len(instalados)} modelos)."}
    except Exception as exc:  # noqa: BLE001
        servicios["ollama"] = {
            "ok": False, "ms": None, "mensaje": f"Ollama no responde en {config.OLLAMA_URL} ({type(exc).__name__}).",
            "como_arreglar": ARREGLO_OLLAMA,
        }
    servicios["ollama"]["url"] = config.OLLAMA_URL

    colecciones: list[dict] = []
    t = time.perf_counter()
    try:
        r = httpx.get(f"{url_rapida(config.QDRANT_URL)}/collections", timeout=2.5)
        r.raise_for_status()
        ms = _ms(t)
        for c in r.json()["result"]["collections"]:
            puntos = None
            try:
                info = httpx.get(f"{url_rapida(config.QDRANT_URL)}/collections/{c['name']}", timeout=2.5).json()["result"]
                puntos = info.get("points_count")
            except Exception:  # noqa: BLE001
                pass
            colecciones.append({"nombre": c["name"], "puntos": puntos, "del_laboratorio": c["name"].startswith("lab_")})
        colecciones.sort(key=lambda c: c["nombre"])
        servicios["qdrant"] = {"ok": True, "ms": ms, "mensaje": f"Qdrant responde ({len(colecciones)} colecciones)."}
    except Exception as exc:  # noqa: BLE001
        servicios["qdrant"] = {
            "ok": False, "ms": None, "mensaje": f"Qdrant no responde en {config.QDRANT_URL} ({type(exc).__name__}).",
            "como_arreglar": ARREGLO_QDRANT,
        }
    servicios["qdrant"]["url"] = config.QDRANT_URL

    base_instalados = {_nombre_base(m) for m in instalados} | set(instalados)
    requeridos = [
        {"nombre": m, "para": para, "instalado": (m in base_instalados or _nombre_base(m) in base_instalados),
         "como_arreglar": f"ollama pull {m}"}
        for m, para in ((config.MODELO_EMBEDDINGS, "embeddings"), (config.MODELO_LLM, "LLM"))
    ]
    lab = next((c for c in colecciones if c["nombre"] == COLECCION_LAB), None)
    return {
        "servicios": servicios,
        "modelos": {"requeridos": requeridos, "instalados": instalados},
        "colecciones": colecciones,
        "coleccion_lab": {"nombre": COLECCION_LAB, "existe": lab is not None, "puntos": lab["puntos"] if lab else 0},
        "config": {
            "modelo_embeddings": config.MODELO_EMBEDDINGS,
            "modelo_llm": config.MODELO_LLM,
            "ollama_url": config.OLLAMA_URL,
            "qdrant_url": config.QDRANT_URL,
        },
        "tokenizador": estado_tokenizer(),
        "listo": all(s["ok"] for s in servicios.values()) and all(m["instalado"] for m in requeridos) and lab is not None,
    }


# ----------------------------------------------------------------------------------------------
# Tokens y embeddings
# ----------------------------------------------------------------------------------------------
class PeticionTexto(BaseModel):
    texto: str = Field(..., max_length=20000)


class PeticionLote(BaseModel):
    textos: list[str] = Field(..., min_length=1, max_length=128)


@router.post("/tokenizar")
def tokenizar_texto(p: PeticionTexto):
    """Tokens reales de bge-m3 (XLM-RoBERTa): [{texto, id, inicio, fin, especial}]."""
    t = time.perf_counter()
    tokens, aviso = tokenizar_bge(p.texto)
    return {"tokens": tokens, "n": len(tokens), "aviso": aviso, "respaldo": aviso is not None, "ms": _ms(t),
            "tokenizador": "bge-m3 (XLM-RoBERTa, SentencePiece)" if aviso is None else "respaldo por palabras"}


@router.post("/embed")
def embed_texto(p: PeticionTexto):
    """Embedding de un texto con bge-m3 y estadísticas del vector."""
    if not p.texto.strip():
        raise ErrorLab("Escribe algún texto para convertirlo en vector.", "", "", 400)
    t = time.perf_counter()
    v = embed_uno(p.texto)
    ms = _ms(t)
    return {"vector": [_r(x) for x in v], **estadisticas_vector(v), "ms": ms, "tokens": contar_tokens(p.texto),
            "modelo": config.MODELO_EMBEDDINGS}


@router.post("/embed_lote")
def embed_lote(p: PeticionLote):
    """Embeddings de varios textos a la vez."""
    t = time.perf_counter()
    m = embed_varios(p.textos)
    return {"vectores": [[_r(x) for x in v] for v in m], "dimensiones": int(m.shape[1]),
            "normas": [_r(np.linalg.norm(v)) for v in m], "ms": _ms(t), "modelo": config.MODELO_EMBEDDINGS}


# ----------------------------------------------------------------------------------------------
# Colección del laboratorio
# ----------------------------------------------------------------------------------------------
class PeticionPreparar(BaseModel):
    forzar: bool = False


@router.post("/coleccion/preparar")
def coleccion_preparar(p: PeticionPreparar | None = None):
    """Crea (si hace falta) la colección lab_nebula con los trozos de datos/documentos."""
    return preparar_coleccion(forzar=bool(p and p.forzar))


@router.get("/coleccion/puntos")
def coleccion_puntos(incluir_vectores: bool = False):
    """Todos los puntos de lab_nebula con coordenadas 2D (PCA)."""
    datos = puntos_coleccion()
    fuentes = datos["fuentes"]
    puntos = []
    for p, (x, y), v in zip(datos["puntos"], datos["xy"], datos["matriz"]):
        item = {**p, "fuente_indice": fuentes.index(p["fuente"]), "x": _r(x), "y": _r(y)}
        if incluir_vectores:
            item["vector"] = [_r(a) for a in v]
        puntos.append(item)
    var = datos["pca"]["varianza"]
    return {
        "coleccion": COLECCION_LAB,
        "n": len(puntos),
        "dimensiones": int(datos["matriz"].shape[1]) if len(puntos) else 0,
        "fuentes": fuentes,
        "varianza_explicada": [_r(var[0], 4), _r(var[1], 4)],
        "puntos": puntos,
    }


@router.post("/proyectar")
def proyectar(p: PeticionTexto):
    """Embedding de un texto + su posición 2D en la misma base PCA que el mapa."""
    t = time.perf_counter()
    v = embed_uno(p.texto)
    ms = _ms(t)
    return {"vector": [_r(x) for x in v], "xy": proyectar_vector(v), "ms": ms,
            "varianza_explicada": [_r(x, 4) for x in puntos_coleccion()["pca"]["varianza"]]}


# ----------------------------------------------------------------------------------------------
# Búsqueda
# ----------------------------------------------------------------------------------------------
_cache_bm25: dict[int, object] = {}


def _bm25_de(datos: dict):
    from rank_bm25 import BM25Okapi

    clave = id(datos)
    if clave not in _cache_bm25:
        _cache_bm25.clear()
        _cache_bm25[clave] = BM25Okapi([tokenizar(p["texto"]) for p in datos["puntos"]])
    return _cache_bm25[clave]


class PeticionBuscar(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(4, ge=1, le=50)
    modo: Literal["vectorial", "bm25", "hibrido"] = "vectorial"


def _buscar(pregunta: str, k: int, modo: str) -> dict:
    datos = puntos_coleccion()
    puntos, matriz = datos["puntos"], datos["matriz"]
    n = len(puntos)
    k = min(k, n)

    t = time.perf_counter()
    q = embed_uno(pregunta)
    ms_embed = _ms(t)

    t = time.perf_counter()
    sims = bm = None
    ids_qdrant: list[str] = []
    if modo in ("vectorial", "hibrido"):
        with con_qdrant():
            r = cliente().query_points(COLECCION_LAB, query=q.tolist(), limit=max(k, CANDIDATOS_HIBRIDO),
                                       with_payload=False)
        ids_qdrant = [str(p.id) for p in r.points]
        normas = np.linalg.norm(matriz, axis=1) * np.linalg.norm(q)
        sims = (matriz @ q) / np.where(normas == 0, 1, normas)
    if modo in ("bm25", "hibrido"):
        bm = np.asarray(_bm25_de(datos).get_scores(tokenizar(pregunta)), dtype=np.float64)

    if modo == "vectorial":
        scores = sims
        orden = [puntos_idx for puntos_idx in np.argsort(-sims)]
    elif modo == "bm25":
        scores = bm
        orden = list(np.argsort(-bm, kind="stable"))
    else:
        lista_v = [{"id": puntos[i]["id"]} for i in np.argsort(-sims)[:CANDIDATOS_HIBRIDO]]
        lista_b = [{"id": puntos[i]["id"]} for i in np.argsort(-bm, kind="stable")[:CANDIDATOS_HIBRIDO]]
        fusion = {f["id"]: f["score"] for f in fusion_rrf([lista_v, lista_b], k=n)}
        scores = np.array([fusion.get(p["id"], 0.0) for p in puntos])
        orden = list(np.argsort(-scores, kind="stable"))
    ms_busqueda = _ms(t)

    rango = {int(i): r for r, i in enumerate(orden, start=1)}
    puntajes = []
    for i, p in enumerate(puntos):
        item = {"id": p["id"], "score": _r(scores[i]), "rango": rango[i]}
        if sims is not None:
            item["score_vectorial"] = _r(sims[i])
        if bm is not None:
            item["score_bm25"] = _r(bm[i])
        puntajes.append(item)
    top = []
    for r, i in enumerate(orden[:k], start=1):
        i = int(i)
        top.append({**puntos[i], **{c: v for c, v in puntajes[i].items() if c != "id"}, "rango": r,
                    "fuente_indice": datos["fuentes"].index(puntos[i]["fuente"])})
    return {
        "datos": datos,
        "q": q,
        "resultado": {
            "pregunta": pregunta,
            "modo": modo,
            "k": k,
            "consulta": {"vector": [_r(x) for x in q], "xy": proyectar_vector(q)},
            "puntajes": puntajes,
            "score_min": _r(float(np.min(scores))) if n else 0,
            "score_max": _r(float(np.max(scores))) if n else 0,
            "top": top,
            "coincide_con_qdrant": (modo != "vectorial") or [t["id"] for t in top] == ids_qdrant[:k],
            "tiempos": {"ms_embed": ms_embed, "ms_busqueda": ms_busqueda, "ms_total": round(ms_embed + ms_busqueda, 1)},
        },
    }


@router.post("/buscar")
def buscar(p: PeticionBuscar):
    """Busca en lab_nebula. Devuelve el puntaje de TODOS los puntos (para animar) y el top-k."""
    return _buscar(p.pregunta, p.k, p.modo)["resultado"]


# ----------------------------------------------------------------------------------------------
# RAG con streaming (Server-Sent Events por POST)
# ----------------------------------------------------------------------------------------------
class PeticionRag(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(4, ge=1, le=12)
    modo: Literal["vectorial", "bm25", "hibrido"] = "vectorial"
    usar_contexto: bool = True
    temperatura: float = Field(0.2, ge=0, le=2)


def _evento(datos: dict) -> str:
    return f"data: {json.dumps(datos, ensure_ascii=False)}\n\n"


@router.post("/rag")
def rag(p: PeticionRag):
    """RAG paso a paso en streaming: embed → busqueda → prompt → token… → fin."""
    if p.usar_contexto:
        puntos_coleccion()  # falla con 409/503 claro ANTES de abrir el stream

    def generar():
        t_total = time.perf_counter()
        try:
            if p.usar_contexto:
                b = _buscar(p.pregunta, p.k, p.modo)["resultado"]
                yield _evento({"paso": "embed", "ms": b["tiempos"]["ms_embed"], "dimensiones": len(b["consulta"]["vector"]),
                               "xy": b["consulta"]["xy"]})
                top = [{c: t[c] for c in ("id", "fuente", "fuente_indice", "seccion", "texto", "score", "rango")} for t in b["top"]]
                yield _evento({"paso": "busqueda", "ms": b["tiempos"]["ms_busqueda"], "modo": p.modo, "top": top})
                mensajes = construir_mensajes(p.pregunta, b["top"])
            else:
                yield _evento({"paso": "embed", "omitido": True, "ms": 0})
                yield _evento({"paso": "busqueda", "omitido": True, "ms": 0, "top": []})
                mensajes = [{"role": "system", "content": SISTEMA_SIN_RAG}, {"role": "user", "content": p.pregunta}]
            texto_prompt = "\n".join(m["content"] for m in mensajes)
            yield _evento({"paso": "prompt", "mensajes": mensajes, "tokens_aprox": contar_tokens(texto_prompt) + 4 * len(mensajes),
                           "caracteres": len(texto_prompt), "usar_contexto": p.usar_contexto,
                           "sistema_es_rag": mensajes[0]["content"] == SISTEMA_RAG})
            respuesta, final = [], None
            t_gen = time.perf_counter()
            primer_token_ms = None
            with con_ollama():
                for parte in cliente_ollama().chat(model=config.MODELO_LLM, messages=mensajes, stream=True,
                                                 options={"temperature": p.temperatura}):
                    trozo = parte.message.content or ""
                    if trozo:
                        if primer_token_ms is None:
                            primer_token_ms = _ms(t_gen)
                        respuesta.append(trozo)
                        yield _evento({"paso": "token", "texto": trozo})
                    if getattr(parte, "done", False):
                        final = parte
            tps = None
            generados = None
            if final is not None and getattr(final, "eval_count", None) and getattr(final, "eval_duration", None):
                generados = int(final.eval_count)
                tps = round(final.eval_count / (final.eval_duration / 1e9), 1)
            yield _evento({
                "paso": "fin",
                "respuesta": "".join(respuesta),
                "ms_total": _ms(t_total),
                "ms_generacion": _ms(t_gen),
                "ms_primer_token": primer_token_ms,
                "tokens_generados": generados,
                "tokens_prompt": int(final.prompt_eval_count) if final is not None and getattr(final, "prompt_eval_count", None) else None,
                "tokens_por_segundo": tps,
                "modelo": config.MODELO_LLM,
                "usar_contexto": p.usar_contexto,
            })
        except ErrorLab as e:
            yield _evento({"paso": "error", **e.a_dict()})
        except Exception as e:  # noqa: BLE001
            yield _evento({"paso": "error", "error": f"{type(e).__name__}: {e}", "como_arreglar": "Mira la consola del servidor."})

    return StreamingResponse(generar(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ----------------------------------------------------------------------------------------------
# Trocear (chunking) con posiciones en el texto original
# ----------------------------------------------------------------------------------------------
class PeticionTrocear(BaseModel):
    texto: str | None = Field(None, max_length=200000)
    fuente: str | None = None
    tamano: int = Field(600, ge=20, le=5000)
    solapamiento: int = Field(100, ge=0, le=2000)
    estrategia: Literal["fijo", "parrafos", "markdown"] = "parrafos"


def _ubicar(original: str, trozo: str, desde: int) -> tuple[int, int, bool]:
    """Busca dónde está `trozo` en `original` (a partir de `desde`). Devuelve (inicio, fin, exacto)."""
    i = original.find(trozo, desde)
    if i == -1:
        i = original.find(trozo)
    if i != -1:
        return i, i + len(trozo), True
    lineas = [ln.strip() for ln in trozo.split("\n") if ln.strip()]
    if not lineas:
        return -1, -1, False
    primero, ultimo = lineas[0][:60], lineas[-1][-60:]
    ini = original.find(primero, desde)
    if ini == -1:
        ini = original.find(primero)
    if ini == -1:
        return -1, -1, False
    f = original.find(ultimo, ini)
    fin = f + len(ultimo) if f != -1 else min(len(original), ini + len(trozo))
    return ini, fin, False


def _cobertura(intervalos: list[tuple[int, int]], total: int) -> float:
    cubierto, fin_actual = 0, -1
    for ini, fin in sorted(i for i in intervalos if i[0] >= 0):
        if ini > fin_actual:
            cubierto += fin - ini
            fin_actual = fin
        elif fin > fin_actual:
            cubierto += fin - fin_actual
            fin_actual = fin
    return round(cubierto / total, 4) if total else 0.0


@router.post("/trocear")
def trocear_endpoint(p: PeticionTrocear):
    """Divide un texto (o un documento de datos/documentos) y devuelve cada trozo con su posición."""
    if p.texto is None and not p.fuente:
        raise ErrorLab("Envía 'texto' o 'fuente' (nombre de un documento).", "", "", 400)
    if p.solapamiento >= p.tamano:
        raise ErrorLab("El solapamiento debe ser menor que el tamaño del trozo.",
                       "Baja el solapamiento o sube el tamaño.", "", 400)
    fuente = p.fuente or "texto.md"
    if p.texto is not None:
        original = p.texto
    else:
        docs = {d["fuente"]: d["texto"] for d in cargar_documentos(config.DIR_DOCUMENTOS)}
        if p.fuente not in docs:
            raise ErrorLab(f"No existe el documento '{p.fuente}'.", f"Elige uno de: {', '.join(sorted(docs))}", "", 404)
        original = docs[p.fuente]

    t = time.perf_counter()
    trozos: list[dict] = []
    if p.estrategia == "fijo":
        paso = max(1, p.tamano - p.solapamiento)
        i = 0
        while i < len(original):
            fin = min(i + p.tamano, len(original))
            trozos.append({"texto": original[i:fin], "inicio": i, "fin": fin, "exacto": True})
            if fin >= len(original):
                break
            i += paso
    elif p.estrategia == "parrafos":
        desde = 0
        for texto in trocear(original, p.tamano, p.solapamiento):
            ini, fin, exacto = _ubicar(original, texto, desde)
            trozos.append({"texto": texto, "inicio": ini, "fin": fin, "exacto": exacto})
            if ini >= 0:
                desde = max(ini + 1, fin - p.solapamiento - 2)
    else:
        desde = 0
        for t_md in trocear_markdown({"fuente": fuente, "texto": original}, p.tamano, p.solapamiento):
            encabezado, _, cuerpo = t_md["texto"].partition("\n")
            ini, fin, exacto = _ubicar(original, cuerpo, desde)
            trozos.append({"texto": t_md["texto"], "cuerpo": cuerpo, "encabezado": encabezado, "seccion": t_md["seccion"],
                           "inicio": ini, "fin": fin, "exacto": exacto})
            if ini >= 0:
                desde = max(ini + 1, fin - p.solapamiento - 2)

    anterior_fin = None
    for n, tr in enumerate(trozos):
        tr["indice"] = n
        tr["longitud"] = len(tr["texto"])
        tr["solapa_con_anterior"] = max(0, anterior_fin - tr["inicio"]) if anterior_fin is not None and tr["inicio"] >= 0 else 0
        if tr["fin"] >= 0:
            anterior_fin = tr["fin"]
    longitudes = [tr["longitud"] for tr in trozos] or [0]
    return {
        "fuente": fuente,
        "estrategia": p.estrategia,
        "tamano": p.tamano,
        "solapamiento": p.solapamiento,
        "texto_original": original,
        "trozos": trozos,
        "estadisticas": {
            "n_trozos": len(trozos),
            "caracteres_originales": len(original),
            "longitud_media": round(sum(longitudes) / len(longitudes), 1),
            "longitud_min": min(longitudes),
            "longitud_max": max(longitudes),
            "caracteres_solapados": sum(tr["solapa_con_anterior"] for tr in trozos),
            "cobertura": _cobertura([(tr["inicio"], tr["fin"]) for tr in trozos], len(original)),
            "palabras_cortadas": sum(
                1 for tr in trozos
                if tr["fin"] > 0 and tr["fin"] < len(original) and re.match(r"\w\w", original[tr["fin"] - 1: tr["fin"] + 1])
            ),
            "ms": _ms(t),
        },
    }


# ----------------------------------------------------------------------------------------------
# Documentos y glosario
# ----------------------------------------------------------------------------------------------
@router.get("/documentos")
def documentos():
    """Los documentos de Nébula Café (datos/documentos) con su texto."""
    docs = []
    for i, d in enumerate(cargar_documentos(config.DIR_DOCUMENTOS)):
        m = re.search(r"^#\s+(.+)$", d["texto"], flags=re.M)
        docs.append({"fuente": d["fuente"], "fuente_indice": i, "titulo": m.group(1).strip() if m else d["fuente"],
                     "caracteres": len(d["texto"]), "texto": d["texto"]})
    return {"documentos": docs, "n": len(docs)}


@router.get("/glosario")
def glosario():
    """Contenido de datos/glosario.json (o {"terminos": []} si aún no existe)."""
    return leer_glosario()
