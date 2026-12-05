"""Endpoints propios de las estaciones #trocear (Cortar documentos) y #rag (RAG en vivo).

    GET  /api/trocear_rag/preguntas          preguntas sugeridas (datos/evaluacion.json) + fuera de dominio
    POST /api/trocear_rag/comparar_tamanos   misma pregunta contra trozos pequeños vs grandes
                                              (colecciones temporales lab_trocear_* que se crean y se borran)
    POST /api/trocear_rag/encabezado         score de cada trozo con y sin "Título — Sección" delante
    POST /api/trocear_rag/verificar          extrae los datos concretos de una respuesta (precios, códigos,
                                              fechas, nombres...) y mira si aparecen en los documentos

Reglas: solo colecciones con prefijo lab_ (aquí lab_trocear_*), nunca toca lab_nebula.
"""
from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
import uuid
from typing import Literal

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from comun import config
from comun.texto import cargar_documentos, trocear, trocear_markdown

from laboratorio.compartido import (
    ErrorLab,
    cliente,
    con_qdrant,
    embed_uno,
    embed_varios,
    nombre_coleccion_lab,
)

router = APIRouter(prefix="/trocear_rag", tags=["trocear y rag"])

PREFIJO_TEMPORAL = nombre_coleccion_lab("trocear_")  # "lab_trocear_"
_lock_experimento = threading.Lock()
_cache_emb: dict[str, np.ndarray] = {}
_MAX_CACHE = 8000


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 1)


def _r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def _documentos() -> list[dict]:
    return cargar_documentos(config.DIR_DOCUMENTOS)


def _titulo(texto: str, defecto: str) -> str:
    m = re.search(r"^#\s+(.+)$", texto, flags=re.M)
    return m.group(1).strip() if m else defecto


def _embed_cacheado(textos: list[str]) -> np.ndarray:
    """Embeddings con caché en memoria (repetir el experimento no recalcula los mismos trozos)."""
    faltan = [t for t in dict.fromkeys(textos) if t not in _cache_emb]
    for i in range(0, len(faltan), 64):
        grupo = faltan[i:i + 64]
        for t, v in zip(grupo, embed_varios(grupo)):
            _cache_emb[t] = np.asarray(v, dtype=np.float64)
    if len(_cache_emb) > _MAX_CACHE:
        for k in list(_cache_emb)[: len(_cache_emb) - _MAX_CACHE]:
            _cache_emb.pop(k, None)
    return np.array([_cache_emb[t] for t in textos])


def _cos_filas(m: np.ndarray, q: np.ndarray) -> np.ndarray:
    normas = np.linalg.norm(m, axis=1) * np.linalg.norm(q)
    return (m @ q) / np.where(normas == 0, 1, normas)


def _norm(s: str) -> str:
    """minúsculas y sin tildes, conservando la longitud (para poder recortar fragmentos)."""
    return "".join(unicodedata.normalize("NFD", c)[0] for c in s.lower())


# ----------------------------------------------------------------------------------------------
# Preguntas sugeridas
# ----------------------------------------------------------------------------------------------
FUERA_DE_DOMINIO = [
    {"id": "fd1", "pregunta": "¿Cuál es la capital de Francia?", "fuente": None, "debe_contener": None,
     "respuesta_ideal": "No lo encuentro en los documentos."},
    {"id": "fd2", "pregunta": "¿Quién ganó el Mundial de fútbol de 2014?", "fuente": None, "debe_contener": None,
     "respuesta_ideal": "No lo encuentro en los documentos."},
]


def _evaluacion() -> list[dict]:
    try:
        datos = json.loads(config.ARCHIVO_EVALUACION.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    return datos.get("preguntas", []) if isinstance(datos, dict) else list(datos)


@router.get("/preguntas")
def preguntas():
    """Preguntas de datos/evaluacion.json (con su respuesta ideal) y algunas fuera de dominio."""
    en_dominio, fuera = [], []
    for p in _evaluacion():
        item = {k: p.get(k) for k in ("id", "pregunta", "fuente", "debe_contener", "respuesta_ideal")}
        (en_dominio if p.get("fuente") else fuera).append(item)
    vistas = {p["pregunta"] for p in fuera}
    fuera += [p for p in FUERA_DE_DOMINIO if p["pregunta"] not in vistas]
    return {"preguntas": en_dominio, "fuera_de_dominio": fuera}


def _ideal_de(pregunta: str) -> dict | None:
    clave = _norm(pregunta).strip(" ¿?¡!.")
    for p in _evaluacion() + FUERA_DE_DOMINIO:
        if _norm(p.get("pregunta", "")).strip(" ¿?¡!.") == clave:
            return p
    return None


# ----------------------------------------------------------------------------------------------
# Experimento: trozos pequeños vs grandes (colecciones temporales lab_trocear_*)
# ----------------------------------------------------------------------------------------------
class ConfigTrozos(BaseModel):
    tamano: int = Field(..., ge=50, le=3000)
    solapamiento: int = Field(0, ge=0, le=1000)


class PeticionComparar(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=1000)
    configs: list[ConfigTrozos] = Field(..., min_length=1, max_length=3)
    k: int = Field(3, ge=1, le=8)
    debe_contener: str | None = Field(None, max_length=300)


def _seccion_en(original: str, pos: int) -> str:
    """Título markdown más cercano por encima de `pos`."""
    seccion = ""
    for m in re.finditer(r"^(#{1,6})\s+(.+)$", original, flags=re.M):
        if m.start() > pos:
            break
        seccion = m.group(2).strip()
    return seccion


def _trozos_corpus(tamano: int, solapamiento: int) -> list[dict]:
    """Trocea los 6 documentos con la estrategia 'párrafos' (comun.trocear), SIN encabezado,
    para que lo único que cambie entre configuraciones sea el tamaño."""
    salida = []
    docs = _documentos()
    for fi, d in enumerate(docs):
        desde = 0
        for texto in trocear(d["texto"], tamano, solapamiento):
            pos = d["texto"].find(texto[:60], desde)
            if pos == -1:
                pos = d["texto"].find(texto[:30])
            if pos >= 0:
                desde = pos + 1
            salida.append({"fuente": d["fuente"], "fuente_indice": fi, "texto": texto,
                           "seccion": _seccion_en(d["texto"], max(pos, 0)), "inicio": pos})
    return salida


def _limpiar_temporales() -> list[str]:
    borradas = []
    with con_qdrant():
        qc = cliente()
        for c in qc.get_collections().collections:
            if c.name.startswith(PREFIJO_TEMPORAL):
                qc.delete_collection(c.name)
                borradas.append(c.name)
    return borradas


def _contiene(texto: str, fragmento: str | None) -> bool | None:
    if not fragmento:
        return None
    return _norm(fragmento) in _norm(texto)


@router.post("/comparar_tamanos")
def comparar_tamanos(p: PeticionComparar):
    """Para cada configuración: trocea los documentos, indexa en una colección temporal lab_trocear_*,
    busca la pregunta, guarda el top-k y BORRA la colección."""
    from qdrant_client.models import Distance, PointStruct, VectorParams

    for c in p.configs:
        if c.solapamiento >= c.tamano:
            raise ErrorLab("El solapamiento debe ser menor que el tamaño del trozo.",
                           "Baja el solapamiento o sube el tamaño.", "", 400)
    with _lock_experimento:
        restos = _limpiar_temporales()  # por si una ejecución anterior se cortó a medias
        t = time.perf_counter()
        q = embed_uno(p.pregunta)
        ms_pregunta = _ms(t)
        resultados = []
        for c in p.configs:
            tiempos: dict[str, float] = {}
            t = time.perf_counter()
            trozos = _trozos_corpus(c.tamano, c.solapamiento)
            tiempos["ms_trocear"] = _ms(t)
            t = time.perf_counter()
            vectores = _embed_cacheado([tr["texto"] for tr in trozos])
            tiempos["ms_embed"] = _ms(t)
            coleccion = nombre_coleccion_lab(f"trocear_{uuid.uuid4().hex[:8]}_{c.tamano}")
            borrada = False
            try:
                with con_qdrant():
                    qc = cliente()
                    t = time.perf_counter()
                    qc.create_collection(coleccion, vectors_config=VectorParams(size=int(vectores.shape[1]),
                                                                                distance=Distance.COSINE))
                    qc.upsert(coleccion, points=[PointStruct(id=i, vector=v.tolist(), payload=tr)
                                                 for i, (tr, v) in enumerate(zip(trozos, vectores))], wait=True)
                    tiempos["ms_indexar"] = _ms(t)
                    t = time.perf_counter()
                    r = qc.query_points(coleccion, query=q.tolist(), limit=p.k, with_payload=True)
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
            sims = _cos_filas(vectores, q)
            top = []
            for rango, punto in enumerate(r.points, start=1):
                pl = punto.payload
                top.append({"rango": rango, "score": _r(punto.score), "texto": pl["texto"], "fuente": pl["fuente"],
                            "fuente_indice": pl["fuente_indice"], "seccion": pl.get("seccion", ""),
                            "longitud": len(pl["texto"]), "contiene": _contiene(pl["texto"], p.debe_contener)})
            longitudes = [len(tr["texto"]) for tr in trozos] or [0]
            rango_respuesta = None
            if p.debe_contener:
                orden = np.argsort(-sims)
                for pos, i in enumerate(orden, start=1):
                    if _contiene(trozos[int(i)]["texto"], p.debe_contener):
                        rango_respuesta = pos
                        break
            resultados.append({
                "tamano": c.tamano, "solapamiento": c.solapamiento, "coleccion": coleccion, "coleccion_borrada": borrada,
                "n_trozos": len(trozos), "longitud_media": _r(sum(longitudes) / len(longitudes), 1),
                "caracteres_contexto": sum(t_["longitud"] for t_ in top),
                "top": top, "rango_trozo_con_respuesta": rango_respuesta,
                "score_medio_todos": _r(float(np.mean(sims))) if len(sims) else 0,
                "tiempos": tiempos,
            })
    return {"pregunta": p.pregunta, "k": p.k, "debe_contener": p.debe_contener, "ms_embed_pregunta": ms_pregunta,
            "estrategia": "parrafos (sin encabezado)", "resultados": resultados,
            "temporales_previas_borradas": restos}


# ----------------------------------------------------------------------------------------------
# Encabezado contextual
# ----------------------------------------------------------------------------------------------
class PeticionEncabezado(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=1000)
    fuente: str
    tamano: int = Field(400, ge=50, le=3000)
    solapamiento: int = Field(50, ge=0, le=1000)
    debe_contener: str | None = Field(None, max_length=300)


@router.post("/encabezado")
def encabezado(p: PeticionEncabezado):
    """Score (coseno con la pregunta) de cada trozo markdown del documento, con y sin el encabezado delante."""
    if p.solapamiento >= p.tamano:
        raise ErrorLab("El solapamiento debe ser menor que el tamaño del trozo.", "", "", 400)
    docs = {d["fuente"]: d for d in _documentos()}
    if p.fuente not in docs:
        raise ErrorLab(f"No existe el documento '{p.fuente}'.", f"Elige uno de: {', '.join(sorted(docs))}", "", 404)
    doc = docs[p.fuente]
    trozos = trocear_markdown(doc, p.tamano, p.solapamiento)
    if not trozos:
        raise ErrorLab("Ese documento no produjo trozos.", "", "", 400)
    t = time.perf_counter()
    q = embed_uno(p.pregunta)
    partes = [tr["texto"].partition("\n") for tr in trozos]
    cuerpos = [c for _, _, c in partes]
    completos = [tr["texto"] for tr in trozos]
    m = _embed_cacheado(cuerpos + completos)
    ms = _ms(t)
    s_sin = _cos_filas(m[: len(trozos)], q)
    s_con = _cos_filas(m[len(trozos):], q)
    salida = []
    for i, (tr, (enc, _, cuerpo)) in enumerate(zip(trozos, partes)):
        salida.append({"indice": i, "seccion": tr["seccion"], "encabezado": enc, "cuerpo": cuerpo,
                       "score_sin": _r(s_sin[i]), "score_con": _r(s_con[i]), "delta": _r(s_con[i] - s_sin[i]),
                       "contiene": _contiene(cuerpo, p.debe_contener)})
    con_respuesta = [x["indice"] for x in salida if x["contiene"]]
    return {
        "pregunta": p.pregunta, "fuente": p.fuente, "titulo": _titulo(doc["texto"], p.fuente),
        "trozos": salida,
        "mejor_sin": int(np.argmax(s_sin)), "mejor_con": int(np.argmax(s_con)),
        "indice_respuesta": con_respuesta[0] if con_respuesta else None,
        "media_delta": _r(float(np.mean(s_con - s_sin))),
        "suben": int(np.sum(s_con > s_sin)), "n": len(salida), "ms": ms,
    }


# ----------------------------------------------------------------------------------------------
# Verificar datos de una respuesta contra los documentos
# ----------------------------------------------------------------------------------------------
class PeticionVerificar(BaseModel):
    textos: list[str] = Field(..., min_length=1, max_length=4)
    pregunta: str | None = Field(None, max_length=1000)


_UNIDADES = (r"(?:g|gr|gramos?|kg|ml|cc|litros?|horas?|hrs?|minutos?|min|segundos?|d[ií]as?(?:\s+h[aá]biles)?|"
             r"semanas?|meses|mes|a[nñ]os?|[oó]rbitas?|grados?|°\s?C|bar|pesos|puntos|locales|personas|tazas?|veces)")
_PATRONES: list[tuple[str, str]] = [
    ("código", r"\b[A-ZÁÉÍÓÚÑ]{1,4}-\d{1,6}\b"),
    ("teléfono", r"(?:\+\d{1,3}\s?)?\(?\d{2,4}\)?[\s-]\d{3,4}[\s-]\d{3,4}\b"),
    ("precio", r"\$\s?\d{1,3}(?:[.,]\d{3})+(?:,\d+)?|\$\s?\d+(?:,\d+)?|[€£]\s?\d+(?:[.,]\d+)?|"
               r"\b\d+(?:[.,]\d+)?\s?(?:€|£|euros?|d[oó]lares|USD|EUR|CLP|pesos)(?!\w)"),
    ("hora", r"\b\d{1,2}:\d{2}(?:\s?(?:hrs?|h|am|pm))?\b"),
    ("fecha", r"\b\d{1,2}\s+de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|"
              r"noviembre|diciembre)(?:\s+de\s+\d{4})?\b"),
    ("porcentaje", r"\b\d+(?:[.,]\d+)?\s?%"),
    ("cantidad", r"\b\d+(?:[.,]\d+)?\s?" + _UNIDADES + r"\b"),
    ("año", r"\b(?:19|20)\d{2}\b"),
    ("número", r"\b\d+(?:[.,]\d+)+\b|\b\d{2,}\b"),
]
_NO_NOMBRES = {
    "el", "la", "los", "las", "un", "una", "sí", "si", "no", "sin", "con", "para", "por", "pero", "según", "segun",
    "además", "ademas", "también", "tambien", "lo", "en", "de", "del", "al", "y", "o", "es", "son", "hay", "puedes",
    "puede", "lamentablemente", "sin embargo", "nota", "fuente", "fuentes", "contexto", "pregunta", "respuesta",
    "importante", "recuerda", "claro", "hola", "gracias", "aquí", "aqui", "este", "esta", "estos", "estas", "eso",
}


def _texto_busqueda(s: str) -> str:
    """Normaliza para comparar: minúsculas, sin tildes, sin separadores de miles, espacios simples."""
    s = _norm(s)
    s = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", s)
    s = s.replace("$ ", "$")
    return re.sub(r"\s+", " ", s)


def _extraer_datos(texto: str) -> list[dict]:
    ocupado = [False] * len(texto)
    datos = []

    def tomar(ini: int, fin: int, tipo: str):
        if any(ocupado[ini:fin]):
            return
        for i in range(ini, fin):
            ocupado[i] = True
        datos.append({"texto": texto[ini:fin], "inicio": ini, "fin": fin, "tipo": tipo})

    for tipo, patron in _PATRONES:
        for m in re.finditer(patron, texto, flags=re.I if tipo in ("fecha", "cantidad") else 0):
            tomar(m.start(), m.end(), tipo)
    # Nombres propios: palabras con mayúscula que NO empiezan frase (secuencias tipo "Altos del Huila").
    for m in re.finditer(r"[A-ZÁÉÍÓÚÑ][a-záéíóúñü]+(?:\s+(?:de|del|la|las|los|el)\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñü]+|"
                         r"\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñü]+)*", texto):
        previo = texto[: m.start()].rstrip()
        if not previo or previo[-1] in ".!?:¿¡\n*-•[(\"'" or previo.endswith("]"):
            continue
        palabra = m.group(0)
        if len(palabra) < 4 or palabra.lower() in _NO_NOMBRES:
            continue
        tomar(m.start(), m.end(), "nombre")
    datos.sort(key=lambda d: d["inicio"])
    return datos


def _buscar_en_docs(dato: str, docs: list[dict], normalizados: list[str]) -> dict | None:
    objetivo = _texto_busqueda(dato).strip()
    if not objetivo:
        return None
    patron = re.compile(r"(?<![\w$])" + re.escape(objetivo) + r"(?!\w)")
    for d, n in zip(docs, normalizados):
        m = patron.search(n)
        if m:
            # Fragmento aproximado del original (buscando el mismo texto sin normalizar los miles).
            base = _norm(d["texto"])
            i = base.find(_norm(dato).strip())
            if i == -1:
                i = base.find(objetivo.lstrip("$")[:12])
            frag = ""
            if i >= 0:
                frag = d["texto"][max(0, i - 70): i + len(dato) + 70].replace("\n", " ").strip()
            return {"fuente": d["fuente"], "fragmento": frag}
    return None


@router.post("/verificar")
def verificar(p: PeticionVerificar):
    """Marca los datos concretos de cada texto como 'aparece en los documentos' o 'no aparece'.

    Es una comprobación sencilla y transparente (búsqueda literal), no un juez perfecto:
    un dato puede estar bien dicho con otras palabras, o aparecer en los documentos en otro contexto.
    """
    docs = _documentos()
    normalizados = [_texto_busqueda(d["texto"]) for d in docs]
    ideal = _ideal_de(p.pregunta) if p.pregunta else None
    salida = []
    for texto in p.textos:
        datos = _extraer_datos(texto)
        for d in datos:
            hallazgo = _buscar_en_docs(d["texto"], docs, normalizados)
            d["en_documentos"] = hallazgo is not None
            if hallazgo:
                d.update(hallazgo)
        normal = _norm(texto)
        salida.append({
            "datos": datos,
            "n_verdaderos": sum(1 for d in datos if d["en_documentos"]),
            "n_sin_respaldo": sum(1 for d in datos if not d["en_documentos"]),
            "dice_no_lo_encuentro": "no lo encuentro" in normal,
            "contiene_dato_clave": _contiene(texto, ideal.get("debe_contener")) if ideal else None,
        })
    return {"resultados": salida, "ideal": ideal}
