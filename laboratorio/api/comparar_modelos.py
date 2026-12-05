"""Endpoints de la estación #comparar-modelos — COMPARAR MODELOS Y DIMENSIONES.

Todo lo que devuelve esta estación se MIDE en vivo con los modelos reales de Ollama o se LEE de Ollama
(/api/tags, /api/show, /api/ps). Lo único que no se puede medir (idiomas de entrenamiento, si el modelo se
entrenó con Matryoshka, qué prefijos recomienda el autor) va marcado como "documentado por el autor".

Embeddings con caché en memoria y en disco (datos/cache_lab/comparar_modelos/<modelo>.npz): la primera vez
se calculan; después las evaluaciones tardan milisegundos.

Endpoints (prefijo /api/comparar_modelos):
  GET  /modelos             ficha lado a lado (Ollama /api/show + /api/tags + /api/ps) y RAM del PC
  POST /embed_todos         la misma frase en todos los modelos (vector, norma, ms, bytes) + LLM como embedder
  POST /tokens              la misma frase cortada por cada tokenizador (6 modelos), con nº de tokens medido
  GET  /tokens_documentos   caracteres por token de cada documento y modelo
  POST /mezclar             coseno entre espacios distintos: error de dimensiones, recortar/rellenar, qwen→1024
  GET  /mapas_mezcla        20 frases: matrices 20×20 dentro de un modelo y entre modelos
  POST /otro_espacio        buscar en lab_nebula (bge-m3) con vectores de otros modelos (Qdrant real)
  POST /alinear             aprender W (768→1024) con N pares y medir hit@5
  POST /evaluar   (SSE)     hit@1/3/5, MRR, nDCG@5 con IC bootstrap por variante (progreso por modelo)
  GET  /prefijos            experimento 4×2 de prefijos (nomic y bge-m3)
  GET  /asimetria           hecho–paráfrasis vs hecho–pregunta por modelo
  GET  /idiomas             6 frases × es/en/pt: mapas 18×18 y aciertos por idioma
  GET  /dominio             mejor score dentro vs fuera de dominio y umbral óptimo por modelo
  POST /velocidad (SSE)     ms por texto, textos/s por tamaño de lote, llamada fría, lote vs individual, CPU
  GET  /fuerza_bruta        latencia medida de matriz @ consulta según N y d
  GET  /matryoshka          truncar 2560…32 dims con y sin renormalizar
  GET  /reducir             truncar vs PCA vs proyección aleatoria (bge-m3)
  GET  /cuantizacion        float64/32/16, int8, binaria (+rescore), PQ: memoria, calidad y cosenos
  GET  /geometria           cosenos al azar reales, varianza acumulada (PCA) y dimensiones atípicas
  POST /metricas            coseno vs producto punto vs euclidiana, con y sin normalizar
  GET  /mayusculas          café/cafe/CAFÉ, papá/papa, NFC/NFD por modelo
  POST /analogia            A − B + C → vecino más cercano por modelo
  GET  /sesgos              profesión × género y regionalismos por modelo
  GET  /posicion            coseno según la posición de la frase clave en un texto largo (truncado)
  GET  /combinar            bge-m3 + nomic concatenados y RRF
  GET  /tipeo               hit@5 según nº de errores de tipeo (bge-m3, nomic, BM25)
  GET  /tamano_trozo        barrido de tamaño de trozo por modelo
  POST /named_vectors       colección Qdrant con dos vectores con nombre {bge: 1024, nomic: 768}
  POST /llm_duelo (SSE)     gemma3:4b vs llama3.1:8b con y sin RAG: respuestas, citas, tokens/s, VRAM
  POST /latencia_etapas (SSE) embed + búsqueda + LLM por combinación embedder+LLM y k

Reglas: solo colecciones lab_* (aquí lab_comparar_*). Nunca toca lab_nebula (solo la consulta).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import random
import re
import statistics
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import defaultdict
from typing import Literal

import numpy as np
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from comun import config
from comun.texto import cargar_documentos, tokenizar, trocear, trocear_documentos

from laboratorio.compartido import (
    COLECCION_LAB,
    ErrorLab,
    cliente,
    cliente_ollama,
    con_qdrant,
    nombre_coleccion_lab,
    tokenizar_bge,
    trozos_documentos,
    url_rapida,
)

router = APIRouter(prefix="/comparar_modelos", tags=["comparar modelos"])

OLLAMA = url_rapida(config.OLLAMA_URL)
DIR_CACHE = config.DIR_DATOS / "cache_lab" / "comparar_modelos"

# ----------------------------------------------------------------------------------------------
# Los modelos. Lo "documentado" NO se puede leer de Ollama: se dice de dónde sale.
# ----------------------------------------------------------------------------------------------
INSTR_QWEN = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "

EMBEDDERS = [
    {
        "id": "all-minilm", "dims_ficha": 384, "corto": "MiniLM",
        "origen": "sentence-transformers/all-MiniLM-L6-v2 (Microsoft MiniLM afinado por SBERT)",
        "idiomas": "Inglés (entrenado con ~1.000 millones de pares de frases en inglés)",
        "matryoshka": "No (no se entrenó para recortar)",
        "prefijos": "No necesita",
        "prefijo_consulta": "", "prefijo_documento": "",
        "mayusculas": "Ignora mayúsculas y tildes (tokenizador 'uncased')",
    },
    {
        "id": "nomic-embed-text", "dims_ficha": 768, "corto": "nomic",
        "origen": "nomic-ai/nomic-embed-text (v1.5 según la librería de Ollama)",
        "idiomas": "Principalmente inglés",
        "matryoshka": "Sí, en v1.5 (documentado: 768 → 512 → 256 → 128 → 64)",
        "prefijos": "Sí: 'search_query: ' en la pregunta y 'search_document: ' en los trozos",
        "prefijo_consulta": "search_query: ", "prefijo_documento": "search_document: ",
        "mayusculas": "Ignora mayúsculas y tildes (tokenizador 'uncased')",
    },
    {
        "id": "bge-m3", "dims_ficha": 1024, "corto": "bge-m3",
        "origen": "BAAI/bge-m3 (Beijing Academy of Artificial Intelligence, 2024)",
        "idiomas": "Multilingüe (más de 100 idiomas)",
        "matryoshka": "No (no se entrenó para recortar)",
        "prefijos": "No necesita",
        "prefijo_consulta": "", "prefijo_documento": "",
        "mayusculas": "Distingue mayúsculas y tildes (tokenizador 'cased')",
    },
    {
        "id": "qwen3-embedding:4b", "dims_ficha": 2560, "corto": "qwen3-emb",
        "origen": "Qwen/Qwen3-Embedding-4B (Alibaba, 2025), cuantizado Q4_K_M por Ollama",
        "idiomas": "Multilingüe (más de 100 idiomas, incluido código)",
        "matryoshka": "Sí (documentado: cualquier tamaño de 32 a 2560)",
        "prefijos": "Recomendado: una instrucción delante de la pregunta ('Instruct: …\\nQuery: …'); los trozos van sin nada",
        "prefijo_consulta": INSTR_QWEN, "prefijo_documento": "",
        "mayusculas": "Distingue mayúsculas y tildes (tokenizador BPE de bytes)",
    },
]
LLMS = [
    {"id": "gemma3:4b", "corto": "gemma3 4B", "origen": "Google Gemma 3 (4B)", "idiomas": "Multilingüe (140+ idiomas)"},
    {"id": "llama3.1:8b", "corto": "llama3.1 8B", "origen": "Meta Llama 3.1 (8B)", "idiomas": "Multilingüe (8 idiomas oficiales, incluido español)"},
]
IDS_EMB = [m["id"] for m in EMBEDDERS]
META = {m["id"]: m for m in EMBEDDERS + LLMS}

# Variantes = modelo + prefijos. "oficial" = el uso que recomienda el autor.
VARIANTES = {
    "all-minilm": {"modelo": "all-minilm", "pq": "", "pd": "", "nombre": "all-minilm (384)"},
    "nomic-embed-text": {"modelo": "nomic-embed-text", "pq": "", "pd": "", "nombre": "nomic SIN prefijos (768)"},
    "nomic-embed-text+prefijos": {"modelo": "nomic-embed-text", "pq": "search_query: ", "pd": "search_document: ",
                                  "nombre": "nomic CON prefijos (768)"},
    "bge-m3": {"modelo": "bge-m3", "pq": "", "pd": "", "nombre": "bge-m3 (1024)"},
    "qwen3-embedding:4b": {"modelo": "qwen3-embedding:4b", "pq": "", "pd": "", "nombre": "qwen3 SIN instrucción (2560)"},
    "qwen3-embedding:4b+instruccion": {"modelo": "qwen3-embedding:4b", "pq": INSTR_QWEN, "pd": "",
                                       "nombre": "qwen3 CON instrucción (2560)"},
}
OFICIAL = {"all-minilm": "all-minilm", "nomic-embed-text": "nomic-embed-text+prefijos", "bge-m3": "bge-m3",
           "qwen3-embedding:4b": "qwen3-embedding:4b+instruccion"}

# ----------------------------------------------------------------------------------------------
# Datos de los experimentos (escritos para esta estación; las preguntas vienen de datos/evaluacion.json)
# ----------------------------------------------------------------------------------------------
# Traducción al inglés de las preguntas de evaluación (para medir búsqueda entre idiomas: pregunta en inglés,
# documentos en español). Traducción hecha a mano para este experimento.
PREGUNTAS_EN = {
    "e01": "How much does the Aurora coffee cost?",
    "e02": "What ingredients are in the Eclipse?",
    "e03": "Can I bring my dog into the Barrio Italia store?",
    "e04": "The machine shows error code E-47, what does it mean?",
    "e05": "How many days off per year do I get for vacation?",
    "e06": "On what date was the company founded?",
    "e07": "How many points do I need to collect to get a free drink?",
    "e08": "Where can I find the internet password?",
    "e09": "How much notice do I need to give to request a shift change?",
    "e10": "The coffee machine locked up with error E-58, what should I do?",
    "e11": "Do you charge extra if I order oat milk?",
    "e12": "How are tips distributed?",
    "e13": "In which city is the coffee roasted?",
    "e14": "Is there a discount if I bring my own thermos?",
    "e15": "How many grams of coffee are used for an espresso?",
    "e16": "What benefit does the Supernova level give?",
    "e17": "What customer code should I give when calling technical support?",
    "e18": "Which countries does the coffee bean come from?",
    "e19": "I'm allergic to walnuts, are the drinks safe?",
}
# Tipo de pregunta (para el desglose por tipo).
TIPO_PREGUNTA = {
    "e01": "precios", "e11": "precios", "e14": "precios",
    "e04": "códigos", "e10": "códigos", "e17": "códigos",
    "e03": "clientes y mascotas", "e07": "clientes y mascotas", "e08": "clientes y mascotas", "e16": "clientes y mascotas",
    "e05": "equipo y turnos", "e09": "equipo y turnos", "e12": "equipo y turnos",
    "e02": "carta y datos", "e06": "carta y datos", "e13": "carta y datos", "e15": "carta y datos",
    "e18": "carta y datos", "e19": "carta y datos",
}
# Preguntas FUERA de dominio (los documentos no tienen la respuesta). e20 viene de evaluacion.json.
FUERA_DOMINIO = [
    "¿Cuál es la capital de Francia?", "¿Quién ganó el Mundial de fútbol de 2014?", "¿Cómo se calcula el área de un círculo?",
    "¿Qué temperatura hace hoy en Madrid?", "¿Quién escribió Cien años de soledad?", "¿Cuántos planetas tiene el sistema solar?",
    "¿Cómo cambio el aceite de mi auto?", "¿Cuál es la mejor serie de Netflix?", "¿Cómo se dice gracias en japonés?",
    "¿Qué es la fotosíntesis?", "¿Cuánto mide el monte Everest?", "¿Cómo instalo Python en Windows?",
    "¿Quién pintó la Mona Lisa?", "¿Cuál es el río más largo del mundo?", "¿Cómo se prepara una paella valenciana?",
    "¿Cuántos huesos tiene el cuerpo humano?",
]
# 20 frases en 5 temas (para mapas de calor y mezclas de espacios).
FRASES_20 = [
    ("animales", "El perro ladra en el parque."), ("animales", "Mi gato duerme todo el día en el sofá."),
    ("animales", "Las ballenas cantan bajo el océano."), ("animales", "El caballo galopa por la pradera."),
    ("comida", "Me encanta el café con leche por la mañana."), ("comida", "La paella lleva arroz y mariscos."),
    ("comida", "Horneé un pastel de chocolate."), ("comida", "La sopa de verduras está caliente."),
    ("tecnología", "Mi computador necesita más memoria RAM."), ("tecnología", "El teléfono se quedó sin batería."),
    ("tecnología", "Instalé una nueva versión del sistema operativo."), ("tecnología", "La red wifi está muy lenta hoy."),
    ("deporte", "El equipo ganó el partido de fútbol."), ("deporte", "Corrí una maratón de 42 kilómetros."),
    ("deporte", "La tenista sacó a más de 200 km/h."), ("deporte", "Nadamos cincuenta largos en la piscina."),
    ("clima", "Mañana lloverá durante toda la tarde."), ("clima", "Hace un calor insoportable en verano."),
    ("clima", "Cayó una nevada enorme en la cordillera."), ("clima", "El viento sopla fuerte desde el mar."),
]
# 6 frases de Nébula en 3 idiomas (traducción hecha para este experimento).
MULTI = [
    ("Nébula Café se fundó en Valparaíso en 2019.", "Nébula Café was founded in Valparaíso in 2019.", "O Nébula Café foi fundado em Valparaíso em 2019."),
    ("Las mascotas pueden quedarse en la terraza.", "Pets can stay on the terrace.", "Os animais de estimação podem ficar no terraço."),
    ("El Café Aurora cuesta 3.900 pesos.", "The Aurora coffee costs 3,900 pesos.", "O Café Aurora custa 3.900 pesos."),
    ("La máquina muestra el error E-47.", "The machine shows error E-47.", "A máquina mostra o erro E-47."),
    ("Cada empleado tiene 15 días de vacaciones.", "Each employee gets 15 days of vacation.", "Cada funcionário tem 15 dias de férias."),
    ("El café se tuesta en Quilpué.", "The coffee is roasted in Quilpué.", "O café é torrado em Quilpué."),
]
IDIOMAS = ["es", "en", "pt"]
# 10 hechos de los documentos: (hecho, paráfrasis, pregunta)
HECHOS = [
    ("Nébula Café fue fundada el 14 de marzo de 2019.", "La empresa nació en marzo de 2019.", "¿Cuándo se fundó Nébula Café?"),
    ("El Café Aurora cuesta $3.900.", "El precio del Aurora es de 3.900 pesos.", "¿Cuánto vale el Café Aurora?"),
    ("En Barrio Italia las mascotas solo pueden estar en la terraza.", "En el local de Barrio Italia los perros deben quedarse en la terraza.",
     "¿Puedo entrar con mi perro al local de Barrio Italia?"),
    ("El código E-47 indica un fallo del caudalímetro del grupo 2.", "Si aparece E-47, falla el medidor de caudal del segundo grupo.",
     "¿Qué significa el error E-47?"),
    ("Cada persona tiene 15 días hábiles de vacaciones al año.", "Los empleados tienen quince días laborables de descanso anual.",
     "¿Cuántos días de vacaciones tengo?"),
    ("Con 50 órbitas se canjea una bebida clásica gratis.", "Juntando cincuenta órbitas te regalan un café clásico.",
     "¿Cuántos puntos necesito para una bebida gratis?"),
    ("La clave del wifi viene impresa en el ticket de compra.", "La contraseña de internet aparece en la boleta.",
     "¿Dónde encuentro la clave del wifi?"),
    ("Las propinas se reparten en partes iguales entre todo el equipo.", "Todo el personal recibe la misma porción de las propinas.",
     "¿Cómo se dividen las propinas?"),
    ("El café se tuesta en la tostaduría El Observatorio, en Quilpué.", "El grano se tuesta en Quilpué.", "¿Dónde se tuesta el café?"),
    ("Quien trae su propio termo recibe un descuento de $200.", "Si llevas tu taza te rebajan 200 pesos.",
     "¿Hay descuento por llevar mi propio vaso?"),
]
PREFIJOS_NOMIC = {"q": "search_query: ", "d": "search_document: "}


# ----------------------------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------------------------
def _r(x, n: int = 4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, n)


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 2)


def _http(ruta: str, cuerpo: dict | None = None, timeout: float = 30):
    """GET/POST JSON a Ollama (para lo que el cliente Python no expone: /api/ps, /api/tags, show verbose)."""
    datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
    req = urllib.request.Request(OLLAMA + ruta, data=datos, headers={"Content-Type": "application/json"} if datos else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error", str(e))
        except Exception:  # noqa: BLE001
            msg = str(e)
        raise ErrorLab(f"Ollama respondió: {msg}", "Revisa el nombre del modelo o la ventana de Ollama.", "ollama", 400) from e
    except Exception as e:  # noqa: BLE001
        raise ErrorLab(f"No puedo hablar con Ollama en {config.OLLAMA_URL}. ¿Está abierto?",
                       "Abre Ollama (menú Inicio → Ollama) o ejecuta 'ollama serve'.", "ollama") from e


_cache_tags = {"t": 0.0, "datos": None}


def _tags() -> dict:
    """{nombre_sin_latest: {size, details}} de los modelos instalados (cache 10 s)."""
    if _cache_tags["datos"] is None or time.time() - _cache_tags["t"] > 10:
        r = _http("/api/tags", timeout=5)
        d = {}
        for m in r.get("models", []):
            nombre = m["name"]
            d[nombre] = m
            if nombre.endswith(":latest"):
                d[nombre[: -len(":latest")]] = m
        _cache_tags.update(t=time.time(), datos=d)
    return _cache_tags["datos"]


def _instalado(modelo: str) -> bool:
    try:
        return modelo in _tags()
    except ErrorLab:
        return False


def _disponibles(ids: list[str]) -> tuple[list[str], list[dict]]:
    ok, faltan = [], []
    for m in ids:
        (ok if _instalado(m) else faltan).append(m)
    return ok, [{"modelo": m, "como_arreglar": f"ollama pull {m}"} for m in faltan]


def _error_modelo(modelo: str, exc: Exception) -> ErrorLab:
    t = str(exc)
    if "not found" in t.lower():
        return ErrorLab(f"Falta el modelo '{modelo}' en Ollama.", f"Descárgalo con: ollama pull {modelo}", "ollama")
    if any(c in t.lower() for c in ("connect", "refused", "10061", "timed out")):
        return ErrorLab(f"No puedo hablar con Ollama en {config.OLLAMA_URL}.", "Abre Ollama o ejecuta 'ollama serve'.", "ollama")
    return ErrorLab(f"Ollama devolvió un error con {modelo}: {t}", "Revisa la ventana de Ollama.", "ollama", 400)


def _embed_crudo(modelo: str, textos: list[str], **kw):
    """Llamada directa a Ollama (sin caché). Devuelve la respuesta completa (embeddings + conteos + tiempos)."""
    try:
        return cliente_ollama().embed(model=modelo, input=list(textos), **kw)
    except Exception as exc:  # noqa: BLE001
        raise _error_modelo(modelo, exc) from exc


# ----------------------------------------------------------------------------------------------
# Caché de embeddings (memoria + disco)
# ----------------------------------------------------------------------------------------------
_mem: dict[str, dict[str, np.ndarray]] = {}
_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
_lock_global = threading.Lock()


def _clave(texto: str) -> str:
    return hashlib.sha1(texto.encode("utf-8")).hexdigest()


def _archivo(modelo: str):
    return DIR_CACHE / (re.sub(r"[^A-Za-z0-9]+", "_", modelo).strip("_") + ".npz")


def _cargar(modelo: str) -> dict:
    if modelo in _mem:
        return _mem[modelo]
    d: dict[str, np.ndarray] = {}
    f = _archivo(modelo)
    if f.exists():
        try:
            with np.load(f, allow_pickle=False) as z:
                for k, v in zip(z["claves"], z["vectores"]):
                    d[str(k)] = v.astype(np.float32)
        except Exception:  # noqa: BLE001 - caché corrupta: se recalcula
            d = {}
    _mem[modelo] = d
    return d


def _guardar(modelo: str) -> None:
    d = _mem.get(modelo) or {}
    if not d:
        return
    try:
        DIR_CACHE.mkdir(parents=True, exist_ok=True)
        f = _archivo(modelo)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, claves=np.array(list(d.keys())), vectores=np.stack(list(d.values())).astype(np.float32))
        tmp.replace(f)
    except Exception:  # noqa: BLE001 - si no se puede escribir, la caché en memoria sigue sirviendo
        pass


def faltantes(modelo: str, textos: list[str]) -> list[str]:
    with _locks[modelo]:
        d = _cargar(modelo)
        vistos, out = set(), []
        for t in textos:
            k = _clave(t)
            if k not in d and k not in vistos:
                vistos.add(k)
                out.append(t)
        return out


def emb(modelo: str, textos: list[str], lote: int = 16) -> np.ndarray:
    """Matriz (n, d) float32 con caché. Calcula solo lo que falta, en lotes."""
    falta = faltantes(modelo, textos)
    if falta:
        with _locks[modelo]:
            d = _cargar(modelo)
            for i in range(0, len(falta), lote):
                parte = falta[i: i + lote]
                r = _embed_crudo(modelo, parte)
                for t, v in zip(parte, r.embeddings):
                    d[_clave(t)] = np.asarray(v, dtype=np.float32)
            _guardar(modelo)
    d = _cargar(modelo)
    return np.stack([d[_clave(t)] for t in textos]).astype(np.float32)


def emb_progresivo(modelo: str, textos: list[str], lote: int = 8):
    """Generador: calcula lo que falta y va diciendo cuánto lleva (para las barras de progreso)."""
    falta = faltantes(modelo, textos)
    total = len(falta)
    if not total:
        yield 0, 0
        return
    hechos = 0
    for i in range(0, total, lote):
        parte = falta[i: i + lote]
        emb(modelo, parte, lote=lote)
        hechos += len(parte)
        yield hechos, total


def _norm_filas(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1, n)


# ----------------------------------------------------------------------------------------------
# Corpus y evaluación
# ----------------------------------------------------------------------------------------------
_corpus: dict = {}


def corpus() -> dict:
    """Trozos (como lab_nebula), preguntas dentro de dominio con sus trozos correctos, y textos extra."""
    if _corpus:
        return _corpus
    trozos = trozos_documentos()
    evaluacion = json.loads(config.ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
    preguntas = []
    for p in evaluacion:
        if p.get("fuera_de_dominio") or not p.get("debe_contener"):
            continue
        rel = [i for i, t in enumerate(trozos) if t["fuente"] == p["fuente"] and p["debe_contener"] in t["texto"]]
        preguntas.append({**p, "relevantes": rel, "en": PREGUNTAS_EN.get(p["id"], p["pregunta"]),
                          "tipo": TIPO_PREGUNTA.get(p["id"], "otros")})
    fuera = [p["pregunta"] for p in evaluacion if p.get("fuera_de_dominio")]
    fuera += [q for q in FUERA_DOMINIO if q not in fuera]
    docs = cargar_documentos(config.DIR_DOCUMENTOS)
    frases_doc = []
    for d in docs:
        for s in re.split(r"(?<=[.!?:])\s+|\n+", d["texto"]):
            s = s.strip().lstrip("#>-|* ").strip()
            if len(s) >= 25 and s not in frases_doc:
                frases_doc.append(s)
    trozos_chicos = [t for d in docs for t in trocear(d["texto"], 200, 40)]
    extra = list(dict.fromkeys(frases_doc + trozos_chicos + [f for _, f in FRASES_20] + [x for fila in MULTI for x in fila] + fuera))
    _corpus.update(trozos=trozos, textos=[t["texto"] for t in trozos], preguntas=preguntas, fuera=fuera,
                   extra=extra, docs=docs)
    return _corpus


def textos_variante(var: str, idioma: str = "es") -> tuple[list[str], list[str]]:
    v = VARIANTES[var]
    c = corpus()
    qs = [p["pregunta"] if idioma == "es" else p["en"] for p in c["preguntas"]]
    return [v["pq"] + q for q in qs], [v["pd"] + t for t in c["textos"]]


def matrices(var: str, idioma: str = "es") -> tuple[np.ndarray, np.ndarray]:
    q, d = textos_variante(var, idioma)
    m = VARIANTES[var]["modelo"]
    return emb(m, q), emb(m, d)


def rangos(S: np.ndarray, relevantes: list[list[int]]) -> list[int]:
    """Posición (1 = primero) del primer trozo correcto para cada pregunta."""
    orden = np.argsort(-S, axis=1, kind="stable")
    out = []
    for i, rel in enumerate(relevantes):
        pos = np.where(np.isin(orden[i], rel))[0]
        out.append(int(pos[0]) + 1 if len(pos) else S.shape[1] + 1)
    return out


def _ndcg5(S_fila: np.ndarray, rel: list[int]) -> float:
    top = np.argsort(-S_fila, kind="stable")[:5]
    dcg = sum(1 / math.log2(i + 2) for i, j in enumerate(top) if j in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(5, len(rel))))
    return dcg / idcg if idcg else 0.0


def _bootstrap(valores: list[float], n: int = 2000, semilla: int = 0) -> list[float]:
    rng = np.random.default_rng(semilla)
    v = np.asarray(valores, dtype=float)
    if len(v) == 0:
        return [0.0, 0.0]
    medias = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return [float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))]


def metricas(S: np.ndarray, relevantes: list[list[int]], con_ic: bool = True) -> dict:
    rg = rangos(S, relevantes)
    h1 = [1.0 if r <= 1 else 0.0 for r in rg]
    h3 = [1.0 if r <= 3 else 0.0 for r in rg]
    h5 = [1.0 if r <= 5 else 0.0 for r in rg]
    rr = [1.0 / r for r in rg]
    nd = [_ndcg5(S[i], rel) for i, rel in enumerate(relevantes)]
    out = {"hit1": _r(np.mean(h1)), "hit3": _r(np.mean(h3)), "hit5": _r(np.mean(h5)), "mrr": _r(np.mean(rr)),
           "ndcg5": _r(np.mean(nd)), "rangos": rg, "n": len(rg)}
    if con_ic:
        out["ic"] = {"hit1": [_r(x) for x in _bootstrap(h1)], "hit3": [_r(x) for x in _bootstrap(h3)],
                     "hit5": [_r(x) for x in _bootstrap(h5)], "mrr": [_r(x) for x in _bootstrap(rr)],
                     "ndcg5": [_r(x) for x in _bootstrap(nd)]}
    return out


def top_k(S: np.ndarray, k: int = 5) -> list[list[int]]:
    return np.argsort(-S, axis=1, kind="stable")[:, :k].tolist()


def recall_vs(S_ref: np.ndarray, S: np.ndarray, k: int = 10) -> float:
    a = top_k(S_ref, k)
    b = top_k(S, k)
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def _rel() -> list[list[int]]:
    return [p["relevantes"] for p in corpus()["preguntas"]]


# ----------------------------------------------------------------------------------------------
# 1 · Ficha de cada modelo (leída de Ollama)
# ----------------------------------------------------------------------------------------------
POOLING = {0: "ninguno", 1: "media de todos los tokens", 2: "token [CLS] (el primero)", 3: "último token", 4: "rank"}
_vocab_cache: dict[str, dict] = {}


def _ram_pc() -> dict:
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return {"total_bytes": int(m.ullTotalPhys), "libre_bytes": int(m.ullAvailPhys), "fuente": "Windows (GlobalMemoryStatusEx)"}
    except Exception:  # noqa: BLE001
        try:
            import os
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            return {"total_bytes": int(total), "libre_bytes": None, "fuente": "sysconf"}
        except Exception:  # noqa: BLE001
            return {"total_bytes": None, "libre_bytes": None, "fuente": "desconocida"}


def _vocab(modelo: str) -> dict:
    """Tamaño de vocabulario y tipo de tokenizador (show verbose; se guarda solo el resumen)."""
    if modelo in _vocab_cache:
        return _vocab_cache[modelo]
    r = _http("/api/show", {"model": modelo, "verbose": True}, timeout=60)
    mi = r.get("model_info", {})
    toks = mi.get("tokenizer.ggml.tokens") or []
    res = {"vocabulario": len(toks) if isinstance(toks, list) else None,
           "tokenizador": mi.get("tokenizer.ggml.model"), "pre": mi.get("tokenizer.ggml.pre"),
           "merges": len(mi.get("tokenizer.ggml.merges") or []) or None}
    _vocab_cache[modelo] = res
    return res


TIPO_TOKENIZADOR = {
    "bert": "WordPiece (BERT)", "t5": "SentencePiece Unigram (XLM-RoBERTa)", "gpt2": "BPE de bytes (estilo GPT-2)",
    "llama": "SentencePiece BPE",
}


def _ficha(modelo: str, ps: dict) -> dict:
    meta = META[modelo]
    tags = _tags()
    if modelo not in tags:
        return {"id": modelo, "instalado": False, "como_arreglar": f"ollama pull {modelo}", **meta}
    show = _http("/api/show", {"model": modelo})
    mi = show.get("model_info", {})
    arq = mi.get("general.architecture", "")
    params = {}
    for linea in (show.get("parameters") or "").splitlines():
        partes = linea.split(None, 1)
        if len(partes) == 2:
            params[partes[0]] = partes[1].strip().strip('"')
    lic = mi.get("general.license") or ""
    if not lic and show.get("license"):
        lic = next((l.strip() for l in show["license"].splitlines() if l.strip()), "")[:80]
    try:
        voc = _vocab(modelo)
    except ErrorLab:
        voc = {}
    cargado = ps.get(modelo) or ps.get(modelo + ":latest")
    det = show.get("details", {})
    return {
        "id": modelo, "instalado": True, **meta,
        "dimensiones": mi.get(f"{arq}.embedding_length"),
        "contexto_modelo": mi.get(f"{arq}.context_length"),
        "num_ctx": int(params["num_ctx"]) if params.get("num_ctx", "").isdigit() else None,
        "contexto_cargado": cargado.get("context_length") if cargado else None,
        "parametros": mi.get("general.parameter_count"), "parametros_txt": det.get("parameter_size"),
        "cuantizacion": det.get("quantization_level"), "familia": det.get("family"), "arquitectura": arq,
        "capas": mi.get(f"{arq}.block_count"), "cabezas_atencion": mi.get(f"{arq}.attention.head_count"),
        "pooling": POOLING.get(mi.get(f"{arq}.pooling_type")) if mi.get(f"{arq}.pooling_type") is not None else None,
        "atencion_causal": mi.get(f"{arq}.attention.causal"),
        "licencia": lic or "—", "capacidades": show.get("capabilities") or [],
        "disco_bytes": tags[modelo].get("size"),
        "memoria_cargado_bytes": cargado.get("size") if cargado else None,
        "vram_cargado_bytes": cargado.get("size_vram") if cargado else None,
        "vocabulario": voc.get("vocabulario"), "tokenizador": TIPO_TOKENIZADOR.get(voc.get("tokenizador"), voc.get("tokenizador")),
        "como_arreglar": f"ollama pull {modelo}",
    }


def _ps() -> dict:
    try:
        r = _http("/api/ps", timeout=5)
    except ErrorLab:
        return {}
    return {m["name"]: m for m in r.get("models", [])}


@router.get("/modelos")
def modelos():
    """Ficha lado a lado. Todo lo numérico sale de Ollama; lo 'documentado' viene de la ficha del autor."""
    t0 = time.perf_counter()
    ps = _ps()
    embedders = [_ficha(m, ps) for m in IDS_EMB]
    llms = [_ficha(m["id"], ps) for m in LLMS]
    return {"embedders": embedders, "llms": llms, "ram_pc": _ram_pc(), "ms": _ms(t0),
            "faltan": [{"modelo": f["id"], "como_arreglar": f["como_arreglar"]} for f in embedders + llms if not f["instalado"]],
            "nota": "Números leídos de Ollama (/api/show, /api/tags, /api/ps). 'idiomas', 'matryoshka' y 'prefijos' "
                    "no están en el archivo del modelo: vienen de la ficha publicada por el autor y en esta estación "
                    "los comprobamos midiendo."}


# ----------------------------------------------------------------------------------------------
# 2 · La misma frase en todos los modelos
# ----------------------------------------------------------------------------------------------
class PeticionTexto(BaseModel):
    texto: str = Field("El perro ladra en el parque.", min_length=1, max_length=2000)
    incluir_llm: bool = False


@router.post("/embed_todos")
def embed_todos(p: PeticionTexto):
    ok, faltan = _disponibles(IDS_EMB)
    salida = []
    for m in ok:
        _embed_crudo(m, [p.texto])  # calentar (si el modelo no estaba cargado, la carga no cuenta)
        tiempos, r = [], None
        for _ in range(3):
            t0 = time.perf_counter()
            r = _embed_crudo(m, [p.texto])
            tiempos.append(_ms(t0))
        v = np.asarray(r.embeddings[0], dtype=np.float32)
        salida.append({
            "modelo": m, "vector": [round(float(x), 6) for x in v], "dimensiones": int(v.shape[0]),
            "norma": _r(np.linalg.norm(v), 6), "min": _r(v.min()), "max": _r(v.max()), "media": _r(v.mean(), 6),
            "desviacion": _r(v.std(), 6), "nbytes_float32": int(v.astype(np.float32).nbytes),
            "primeros10": [round(float(x), 4) for x in v[:10]], "ms": _r(statistics.median(tiempos), 2),
            "ms_intentos": tiempos, "tokens": getattr(r, "prompt_eval_count", None),
            "forma": f"({int(v.shape[0])},)",
        })
    llm = []
    if p.incluir_llm:
        for m in [x["id"] for x in LLMS]:
            if not _instalado(m):
                llm.append({"modelo": m, "error": f"No está instalado (ollama pull {m})"})
                continue
            t0 = time.perf_counter()
            try:
                r = cliente_ollama().embed(model=m, input=[p.texto])
                v = np.asarray(r.embeddings[0], dtype=np.float32)
                llm.append({"modelo": m, "dimensiones": int(v.shape[0]), "norma": _r(np.linalg.norm(v)), "ms": _ms(t0)})
            except Exception as exc:  # noqa: BLE001 - aquí el error ES el resultado
                llm.append({"modelo": m, "error": str(exc), "ms": _ms(t0)})
    return {"texto": p.texto, "modelos": salida, "faltan": faltan, "llm_como_embedder": llm}


# ----------------------------------------------------------------------------------------------
# 3 · Tokenizadores lado a lado (reconstruidos con el vocabulario que trae cada modelo en Ollama)
# ----------------------------------------------------------------------------------------------
_RE_QWEN = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
_RE_LLAMA = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
_tokenizadores: dict[str, dict] = {}
_lock_tok = threading.Lock()
TODOS_TOK = IDS_EMB + [m["id"] for m in LLMS]


def _tokenizador(modelo: str) -> dict | None:
    """Construye el tokenizador del modelo con el vocabulario (y merges) que guarda el propio archivo GGUF.

    WordPiece (all-minilm, nomic): llama.cpp guarda el inicio de palabra con '▁' y quita el '##' de las
    continuaciones; aquí se deshace esa conversión. bge-m3 usa su tokenizer.json real (compartido.py).
    """
    if modelo == "bge-m3":
        return {"tipo": "t5"}
    with _lock_tok:
        if modelo in _tokenizadores:
            return _tokenizadores[modelo]
        from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers

        mi = _http("/api/show", {"model": modelo, "verbose": True}, timeout=120).get("model_info", {})
        toks = mi.get("tokenizer.ggml.tokens") or []
        tipo = mi.get("tokenizer.ggml.model")
        if tipo == "bert":
            vocab = {}
            for i, t in enumerate(toks):
                k = t[1:] if t.startswith("▁") else t if (t.startswith("[") and t.endswith("]")) else "##" + t
                vocab.setdefault(k, i)
            tk = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]", max_input_chars_per_word=100))
            tk.normalizer = normalizers.BertNormalizer(lowercase=True, strip_accents=True, clean_text=True, handle_chinese_chars=True)
            tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
            esp = ["[CLS]", "[SEP]"]
        elif tipo == "gpt2":
            vocab = {t: i for i, t in enumerate(toks)}
            merges = [tuple(x.split(" ", 1)) for x in mi.get("tokenizer.ggml.merges") or []]
            tk = Tokenizer(models.BPE(vocab, merges, fuse_unk=False))
            patron = _RE_QWEN if mi.get("tokenizer.ggml.pre") == "qwen2" else _RE_LLAMA
            tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(patron), behavior="isolated"),
                                                        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
            esp = ["<|endoftext|>"] if "qwen" in modelo else ["<|begin_of_text|>"]
        elif tipo == "llama":
            vocab = {t: i for i, t in enumerate(toks)}
            merges = [tuple(x.split(" ", 1)) for x in mi.get("tokenizer.ggml.merges") or []]
            tk = Tokenizer(models.BPE(vocab, merges, byte_fallback=True, fuse_unk=True))
            tk.normalizer = normalizers.Replace(" ", "▁")
            esp = ["<bos>"]
        else:
            return None
        res = {"tipo": tipo, "tk": tk, "especiales": esp, "vocabulario": len(toks)}
        _tokenizadores[modelo] = res
        return res


def _contar_ollama(modelo: str, texto: str) -> int | None:
    """Cuántos tokens dice Ollama que procesó (prompt_eval_count). Embedders con /api/embed; LLM con generate crudo."""
    if modelo in IDS_EMB:
        return getattr(_embed_crudo(modelo, [texto]), "prompt_eval_count", None)
    r = _http("/api/generate", {"model": modelo, "prompt": texto, "raw": True, "stream": False, "options": {"num_predict": 1}}, timeout=120)
    return r.get("prompt_eval_count")


def _piezas(modelo: str, texto: str) -> dict:
    info = _tokenizador(modelo)
    if info is None:
        return {"piezas": [], "especiales": [], "metodo": "no disponible"}
    if info["tipo"] == "t5":
        toks, aviso = tokenizar_bge(texto)
        piezas = [{"texto": texto[t["inicio"]:t["fin"]] or t["texto"], "crudo": t["texto"], "id": t["id"]} for t in toks if not t["especial"]]
        esp = [t["texto"] for t in toks if t["especial"]]
        return {"piezas": piezas, "especiales": esp, "metodo": "tokenizer.json real de bge-m3" if not aviso else "respaldo por palabras",
                "aviso": aviso, "vocabulario": 250002}
    enc = info["tk"].encode(texto)
    piezas = [{"texto": texto[a:b], "crudo": t, "id": i} for t, i, (a, b) in zip(enc.tokens, enc.ids, enc.offsets)]
    return {"piezas": piezas, "especiales": info["especiales"], "metodo": "vocabulario del archivo GGUF (reconstruido)",
            "vocabulario": info["vocabulario"]}


class PeticionTokens(BaseModel):
    texto: str = Field("La máquina muestra el código E-47, ¿qué significa? El Café Aurora cuesta $3.900.", min_length=1, max_length=1500)


@router.post("/tokens")
def tokens(p: PeticionTokens):
    ok, faltan = _disponibles(TODOS_TOK)
    salida = []
    for m in ok:
        t0 = time.perf_counter()
        try:
            pz = _piezas(m, p.texto)
        except Exception as exc:  # noqa: BLE001
            pz = {"piezas": [], "especiales": [], "metodo": f"no se pudo reconstruir: {exc}"}
        n_ollama = _contar_ollama(m, p.texto)
        n = len(pz["piezas"])
        salida.append({
            "modelo": m, "tipo": "embedder" if m in IDS_EMB else "llm", **pz, "n_piezas": n,
            "n_ollama": n_ollama, "coincide": n_ollama is not None and n + len(pz["especiales"]) == n_ollama,
            "caracteres": len(p.texto), "car_por_token": _r(len(p.texto) / n, 2) if n else None, "ms": _ms(t0),
        })
    return {"texto": p.texto, "modelos": salida, "faltan": faltan,
            "nota": "n_ollama = tokens que Ollama dice haber procesado (prompt_eval_count); incluye los especiales "
                    "de inicio/fin. 'coincide' compara con nuestra reconstrucción + especiales."}


_cache_tok_docs: dict = {}


@router.get("/tokens_documentos")
def tokens_documentos():
    """Caracteres por token de cada documento. Se cuenta párrafo a párrafo con Ollama (prompt_eval_count menos los
    especiales) para que ningún párrafo pase del contexto de all-minilm (256)."""
    ok, faltan = _disponibles(IDS_EMB)
    clave = tuple(ok)
    if clave in _cache_tok_docs:
        return _cache_tok_docs[clave]
    docs = corpus()["docs"]
    filas = []
    especiales = {}
    for m in ok:
        especiales[m] = (_contar_ollama(m, "a") or 1) - 1  # "a" es 1 token en todos: el resto son especiales
    for d in docs:
        parrafos = [x for x in re.split(r"\n\s*\n", d["texto"]) if x.strip()]
        fila = {"fuente": d["fuente"], "caracteres": len(d["texto"]), "modelos": {}}
        for m in ok:
            r = _embed_crudo(m, parrafos)
            # prompt_eval_count viene sumado para todo el lote
            total = (getattr(r, "prompt_eval_count", 0) or 0) - especiales[m] * len(parrafos)
            fila["modelos"][m] = {"tokens": total, "car_por_token": _r(len(d["texto"]) / total, 2) if total else None}
        filas.append(fila)
    res = {"documentos": filas, "especiales": especiales, "faltan": faltan}
    _cache_tok_docs[clave] = res
    return res


# ----------------------------------------------------------------------------------------------
# 4 · ¿Se pueden mezclar?
# ----------------------------------------------------------------------------------------------
class PeticionMezclar(BaseModel):
    palabra_a: str = Field("perro", min_length=1, max_length=300)
    palabra_b: str = Field("gato", min_length=1, max_length=300)


def _cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@router.post("/mezclar")
def mezclar(p: PeticionMezclar):
    ok, faltan = _disponibles(IDS_EMB)
    if "bge-m3" not in ok:
        raise ErrorLab("Este experimento necesita bge-m3.", "ollama pull bge-m3", "ollama")
    v = {m: emb(m, [p.palabra_a, p.palabra_b]) for m in ok}
    res: dict = {"palabra_a": p.palabra_a, "palabra_b": p.palabra_b, "faltan": faltan}
    bge = v["bge-m3"]
    res["control"] = {"modelo": "bge-m3", "a_con_a": _r(_cos(bge[0], bge[0])), "a_con_b": _r(_cos(bge[0], bge[1]))}
    if "nomic-embed-text" in ok:
        nom = v["nomic-embed-text"]
        # 1) intentar el coseno directamente: error de dimensiones (el mismo que da comun.similitud_coseno / numpy)
        from comun.vectores import similitud_coseno
        try:
            similitud_coseno(nom[0], bge[0])
            error = None
        except Exception as exc:  # noqa: BLE001 - el error ES el resultado
            error = f"{type(exc).__name__}: {exc}"
        res["error_dimensiones"] = {"forma_a": list(nom[0].shape), "forma_b": list(bge[0].shape), "error": error}
        # 2) recortar bge a 768 (y renormalizar) o rellenar nomic con ceros hasta 1024
        recortado = bge[0][:768] / np.linalg.norm(bge[0][:768])
        relleno = np.concatenate([nom[0], np.zeros(1024 - 768, dtype=np.float32)])
        res["recortar_rellenar"] = {
            "recortar_bge_a_768": _r(_cos(nom[0], recortado)),
            "rellenar_nomic_a_1024": _r(_cos(relleno, bge[0])),
            "mismo_modelo_nomic": _r(_cos(nom[0], nom[0])),
            "nomic_a_vs_b": _r(_cos(nom[0], nom[1])),
            "bge_a_vs_b": _r(_cos(bge[0], bge[1])),
            "vector_relleno_760_775": [round(float(x), 4) for x in relleno[760:776]],
        }
    if "qwen3-embedding:4b" in ok:
        qw = v["qwen3-embedding:4b"]
        q1024 = qw[:, :1024] / np.linalg.norm(qw[:, :1024], axis=1, keepdims=True)
        res["misma_dimension"] = {
            "qwen_recortado_dims": 1024,
            "a_qwen_vs_a_bge": _r(_cos(q1024[0], bge[0])),
            "b_qwen_vs_b_bge": _r(_cos(q1024[1], bge[1])),
            "a_qwen_vs_b_qwen": _r(_cos(q1024[0], q1024[1])),
            "a_bge_vs_b_bge": _r(_cos(bge[0], bge[1])),
            "a_qwen_vs_a_qwen": _r(_cos(q1024[0], q1024[0])),
        }
    return res


@router.get("/dimension_suelta")
def dimension_suelta(d1: int = 0, d2: int = 37):
    """Las 20 frases vistas solo con DOS dimensiones (d1, d2) frente a la matriz de cosenos completa (bge-m3 y nomic)."""
    ok, faltan = _disponibles(["bge-m3", "nomic-embed-text"])
    frases = [f for _, f in FRASES_20]
    temas = [t for t, _ in FRASES_20]
    salida = {}
    for m in ok:
        V = _norm_filas(emb(m, frases))
        a, b = min(d1, V.shape[1] - 1), min(d2, V.shape[1] - 1)
        P = V[:, [a, b]]
        S = V @ V.T

        def mismo_tema(M):
            M = M.copy()
            np.fill_diagonal(M, -np.inf)
            return _r(np.mean([temas[int(np.argmax(M[i]))] == temas[i] for i in range(len(M))]))

        D2 = -np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)  # vecino más cercano en el plano (d1, d2)
        salida[m] = {"puntos": np.round(P, 4).tolist(), "matriz": np.round(S, 4).tolist(), "d1": a, "d2": b,
                     "vecino_mismo_tema_2d": mismo_tema(D2), "vecino_mismo_tema_completo": mismo_tema(S)}
    return {"frases": frases, "temas": temas, "modelos": salida, "faltan": faltan, "azar": _r(3 / 19)}


@router.get("/mapas_mezcla")
def mapas_mezcla():
    """20 frases: coseno dentro de bge-m3, dentro de nomic y ENTRE nomic y bge-m3 (truncado a 768 y renormalizado)."""
    ok, faltan = _disponibles(["bge-m3", "nomic-embed-text"])
    if len(ok) < 2:
        raise ErrorLab("Necesito bge-m3 y nomic-embed-text.", " / ".join(f["como_arreglar"] for f in faltan), "ollama")
    frases = [f for _, f in FRASES_20]
    B = _norm_filas(emb("bge-m3", frases))
    N = _norm_filas(emb("nomic-embed-text", frases))
    Bt = _norm_filas(B[:, :768])
    Np = np.concatenate([N, np.zeros((len(frases), 1024 - 768), dtype=np.float32)], axis=1)

    def resumen(M):
        diag = np.diag(M)
        fuera = M[~np.eye(len(M), dtype=bool)]
        aciertos = int(np.sum(np.argmax(M, axis=1) == np.arange(len(M))))
        return {"diagonal_media": _r(diag.mean()), "fuera_media": _r(fuera.mean()), "aciertos": aciertos, "n": len(M)}

    mats = {"dentro_bge": B @ B.T, "dentro_nomic": N @ N.T, "entre_nomic_bge768": N @ Bt.T, "entre_nomic0_bge": Np @ B.T}
    return {"frases": frases, "temas": [t for t, _ in FRASES_20],
            "matrices": {k: np.round(m, 4).tolist() for k, m in mats.items()},
            "resumen": {k: resumen(m) for k, m in mats.items()}, "azar": _r(1 / len(frases))}


class PeticionOtroEspacio(BaseModel):
    pregunta: str = Field("¿Puedo entrar con mi perro al local de Barrio Italia?", min_length=1, max_length=500)


@router.post("/otro_espacio")
def otro_espacio(p: PeticionOtroEspacio):
    """Busca en la colección REAL lab_nebula (indexada con bge-m3) usando el vector de cada modelo."""
    ok, faltan = _disponibles(IDS_EMB)
    qc = cliente()
    with con_qdrant():
        if not qc.collection_exists(COLECCION_LAB):
            raise ErrorLab("La colección lab_nebula todavía no existe.", "Ve al Panel de control y pulsa 'Preparar datos de práctica'.",
                           "qdrant", 409)
        info = qc.get_collection(COLECCION_LAB)
    dims_col = info.config.params.vectors.size
    intentos = []
    vectores = {m: emb(m, [VARIANTES[OFICIAL[m]]["pq"] + p.pregunta])[0] for m in ok}
    pruebas = [(m, m, vectores[m]) for m in ok]
    if "qwen3-embedding:4b" in vectores:
        q = vectores["qwen3-embedding:4b"][:1024]
        pruebas.append(("qwen3-embedding:4b[:1024]", "qwen3-embedding:4b", q / np.linalg.norm(q)))
    c = corpus()
    indice_texto = {t: i for i, t in enumerate(c["textos"])}
    relevantes = next((q["relevantes"] for q in c["preguntas"] if q["pregunta"].strip() == p.pregunta.strip()), None)
    for etiqueta, m, v in pruebas:
        t0 = time.perf_counter()
        fila = {"etiqueta": etiqueta, "modelo": m, "dimensiones": int(v.shape[0]), "dims_coleccion": dims_col}
        try:
            r = qc.query_points(COLECCION_LAB, query=v.tolist(), limit=5, with_payload=True)
            fila["top"] = [{"fuente": pt.payload.get("fuente"), "seccion": pt.payload.get("seccion"), "score": _r(pt.score),
                            "texto": (pt.payload.get("texto") or "")[:160],
                            "correcto": (indice_texto.get(pt.payload.get("texto")) in relevantes) if relevantes is not None else None}
                           for pt in r.points]
            fila["error"] = None
        except Exception as exc:  # noqa: BLE001 - el error de Qdrant ES el resultado
            t = str(exc)
            m_err = re.search(r'"error":"([^"]+)"', t)
            fila["error"] = m_err.group(1) if m_err else t[:300]
            fila["top"] = []
        fila["ms"] = _ms(t0)
        intentos.append(fila)
    # hit@5 en las preguntas: bge-m3 contra su índice vs qwen recortado a 1024 contra el MISMO índice
    resumen = {}
    rel = _rel()
    Qb, D = matrices("bge-m3")
    resumen["bge-m3 en índice bge-m3"] = metricas(Qb @ D.T, rel, con_ic=False)
    if "qwen3-embedding:4b" in ok:
        Qq, _ = matrices("qwen3-embedding:4b+instruccion")
        resumen["qwen3[:1024] en índice bge-m3"] = metricas(_norm_filas(Qq[:, :1024]) @ D.T, rel, con_ic=False)
    if "nomic-embed-text" in ok:
        Qn, Dn = matrices("nomic-embed-text+prefijos")
        Qn0, _ = matrices("nomic-embed-text")
        resumen["nomic con prefijos en índice nomic con prefijos"] = metricas(Qn @ Dn.T, rel, con_ic=False)
        resumen["nomic pregunta SIN prefijo en índice CON prefijos"] = metricas(Qn0 @ Dn.T, rel, con_ic=False)
    for v in resumen.values():
        v.pop("rangos", None)
    return {"pregunta": p.pregunta, "coleccion": COLECCION_LAB, "dims_coleccion": dims_col, "intentos": intentos,
            "resumen": resumen, "faltan": faltan, "azar_hit5": _r(5 / len(corpus()["trozos"]))}


class PeticionAlinear(BaseModel):
    n_pares: int = Field(200, ge=5, le=2000)
    ridge: float = Field(0.01, ge=0, le=10)


@router.post("/alinear")
def alinear(p: PeticionAlinear):
    """Aprende W (768→1024) que lleva vectores de nomic al espacio de bge-m3 con N frases emparejadas.

    Entrenamiento: frases de los documentos, trozos chicos, frases de ejemplo (nunca las preguntas de evaluación).
    Prueba: las preguntas de evaluación (nomic → W) buscadas contra los trozos indexados con bge-m3.
    """
    ok, faltan = _disponibles(["bge-m3", "nomic-embed-text"])
    if len(ok) < 2:
        raise ErrorLab("Necesito bge-m3 y nomic-embed-text.", " / ".join(f["como_arreglar"] for f in faltan), "ollama")
    c = corpus()
    extra = c["extra"]
    n = min(p.n_pares, len(extra))
    entrenamiento = random.Random(7).sample(extra, n)
    Xn = emb("nomic-embed-text", entrenamiento).astype(np.float64)
    Yb = emb("bge-m3", entrenamiento).astype(np.float64)
    t0 = time.perf_counter()
    # Ridge: W = (XᵀX + λI)⁻¹ XᵀY  (con λ chico es casi mínimos cuadrados; evita que explote cuando N < 768)
    W = np.linalg.solve(Xn.T @ Xn + p.ridge * np.eye(Xn.shape[1]), Xn.T @ Yb)
    ms_ajuste = _ms(t0)
    rel = _rel()
    qs = [x["pregunta"] for x in c["preguntas"]]
    Db = emb("bge-m3", c["textos"])
    Qb = emb("bge-m3", qs)
    Qn = emb("nomic-embed-text", qs)
    Qmap = _norm_filas((Qn.astype(np.float64) @ W).astype(np.float32))
    Qpad = _norm_filas(np.concatenate([Qn, np.zeros((len(qs), 256), dtype=np.float32)], axis=1))
    cos_q = np.sum(Qmap * _norm_filas(Qb), axis=1)
    sal = {}
    for nombre, Q in (("sin_mapear_relleno", Qpad), ("con_W", Qmap), ("mismo_modelo_bge", Qb)):
        m = metricas(Q @ Db.T, rel, con_ic=False)
        m.pop("rangos")
        sal[nombre] = m
    return {"n_pares": n, "parametros_W": int(W.size), "ms_ajuste": ms_ajuste, "resultados": sal,
            "coseno_mapeado_vs_real": {"media": _r(cos_q.mean()), "min": _r(cos_q.min()), "max": _r(cos_q.max())},
            "disponibles": len(extra), "azar_hit5": _r(5 / len(c["trozos"]))}


# ----------------------------------------------------------------------------------------------
# 5 · Calidad: ¿cuál busca mejor?  (SSE con progreso por modelo)
# ----------------------------------------------------------------------------------------------
class PeticionEvaluar(BaseModel):
    variantes: list[str] = Field(default_factory=lambda: list(VARIANTES))
    idiomas: list[Literal["es", "en"]] = Field(default_factory=lambda: ["es", "en"])


def _sse(gen):
    def envoltura():
        try:
            for ev in gen:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except ErrorLab as e:
            yield "data: " + json.dumps({"paso": "error", "error": e.mensaje, "como_arreglar": e.como_arreglar}, ensure_ascii=False) + "\n\n"
        except Exception as e:  # noqa: BLE001
            yield "data: " + json.dumps({"paso": "error", "error": f"{type(e).__name__}: {e}",
                                          "como_arreglar": "Mira la consola del servidor."}, ensure_ascii=False) + "\n\n"
    return StreamingResponse(envoltura(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def _resultado_variante(var: str, idioma: str) -> dict:
    Q, D = matrices(var, idioma)
    S = Q @ D.T
    m = metricas(S, _rel())
    tops = top_k(S, 5)
    m["top5"] = tops
    m["scores_top5"] = [[_r(S[i, j]) for j in fila] for i, fila in enumerate(tops)]
    m["mejor_score"] = [_r(S[i].max()) for i in range(len(S))]
    return m


@router.post("/evaluar")
def evaluar(p: PeticionEvaluar):
    variantes = [v for v in p.variantes if v in VARIANTES]

    def gen():
        c = corpus()
        t_inicio = time.perf_counter()
        yield {"paso": "inicio", "variantes": variantes, "idiomas": p.idiomas, "n_trozos": len(c["trozos"]),
               "n_preguntas": len(c["preguntas"]),
               "preguntas": [{"id": q["id"], "pregunta": q["pregunta"], "en": q["en"], "tipo": q["tipo"], "fuente": q["fuente"],
                              "debe_contener": q["debe_contener"], "relevantes": q["relevantes"]} for q in c["preguntas"]],
               "trozos": [{"i": i, "fuente": t["fuente"], "seccion": t["seccion"], "texto": t["texto"][:220]}
                          for i, t in enumerate(c["trozos"])]}
        for var in variantes:
            modelo = VARIANTES[var]["modelo"]
            if not _instalado(modelo):
                yield {"paso": "falta", "variante": var, "modelo": modelo, "como_arreglar": f"ollama pull {modelo}"}
                continue
            t0 = time.perf_counter()
            textos = []
            for idioma in p.idiomas:
                q, d = textos_variante(var, idioma)
                textos += d + q
            yield {"paso": "modelo", "variante": var, "modelo": modelo, "nombre": VARIANTES[var]["nombre"],
                   "por_calcular": len(faltantes(modelo, textos)), "total": len(set(textos))}
            for hechos, total in emb_progresivo(modelo, textos):
                if total:
                    yield {"paso": "progreso", "variante": var, "hechos": hechos, "total": total}
            res = {idioma: _resultado_variante(var, idioma) for idioma in p.idiomas}
            dims = int(emb(modelo, [c["textos"][0]]).shape[1])
            yield {"paso": "resultado", "variante": var, "modelo": modelo, "nombre": VARIANTES[var]["nombre"],
                   "dimensiones": dims, "ms": _ms(t0), "resultados": res}
        yield {"paso": "fin", "ms_total": _ms(t_inicio)}

    return _sse(gen())


def _resumen(S: np.ndarray, rel=None) -> dict:
    m = metricas(S, rel or _rel(), con_ic=False)
    m.pop("rangos", None)
    return m


def _trozo_corto(i: int) -> dict:
    t = corpus()["trozos"][i]
    return {"i": i, "fuente": t["fuente"], "seccion": t["seccion"], "texto": t["texto"][:200]}


# ----------------------------------------------------------------------------------------------
# 6 · Prefijos de tarea (4 × 2) y asimetría pregunta/documento
# ----------------------------------------------------------------------------------------------
CONFIG_PREFIJOS = {
    "sin": ("", "", "Sin prefijos"),
    "ambos": ("search_query: ", "search_document: ", "Ambos correctos"),
    "invertidos": ("search_document: ", "search_query: ", "Invertidos"),
    "solo_consulta": ("search_query: ", "", "Solo en la pregunta"),
}
_cache_simple: dict = {}


@router.get("/prefijos")
def prefijos():
    ok, faltan = _disponibles(["nomic-embed-text", "bge-m3"])
    clave = ("prefijos", tuple(ok))
    if clave in _cache_simple:
        return _cache_simple[clave]
    c = corpus()
    rel = _rel()
    qs = [p["pregunta"] for p in c["preguntas"]]
    tabla_ = {}
    ejemplos = {}
    for m in ok:
        tabla_[m] = {}
        S_por = {}
        for k, (pq, pd, nombre) in CONFIG_PREFIJOS.items():
            Q = emb(m, [pq + q for q in qs])
            D = emb(m, [pd + t for t in c["textos"]])
            S = Q @ D.T
            S_por[k] = S
            tabla_[m][k] = {"nombre": nombre, "prefijo_pregunta": pq, "prefijo_trozo": pd, **_resumen(S, rel)}
        # ejemplo: la pregunta cuyo primer trozo correcto más sube de "sin" a "ambos"
        r0 = rangos(S_por["sin"], rel)
        r1 = rangos(S_por["ambos"], rel)
        i = int(np.argmax(np.array(r0) - np.array(r1)))
        ejemplos[m] = {
            "pregunta": qs[i], "relevantes": rel[i], "rango_sin": r0[i], "rango_ambos": r1[i],
            "top3_sin": [{**_trozo_corto(j), "score": _r(S_por["sin"][i, j])} for j in top_k(S_por["sin"][i:i + 1], 3)[0]],
            "top3_ambos": [{**_trozo_corto(j), "score": _r(S_por["ambos"][i, j])} for j in top_k(S_por["ambos"][i:i + 1], 3)[0]],
        }
    res = {"tabla": tabla_, "ejemplos": ejemplos, "faltan": faltan, "n_preguntas": len(qs)}
    _cache_simple[clave] = res
    return res


@router.get("/asimetria")
def asimetria():
    """coseno(hecho, paráfrasis) vs coseno(hecho, pregunta). Una pregunta no "se parece" a su respuesta como una paráfrasis."""
    ok, faltan = _disponibles(IDS_EMB)
    variantes = []
    for m in ok:
        variantes.append((m, "", "", f"{m}"))
        if m == "nomic-embed-text":
            variantes.append((m, "search_query: ", "search_document: ", "nomic CON prefijos"))
        if m == "qwen3-embedding:4b":
            variantes.append((m, INSTR_QWEN, "", "qwen3 CON instrucción"))
    filas = []
    for m, pq, pd, nombre in variantes:
        H = emb(m, [pd + h for h, _, _ in HECHOS])
        P = emb(m, [pd + p for _, p, _ in HECHOS])
        Q = emb(m, [pq + q for _, _, q in HECHOS])
        cp = np.sum(_norm_filas(H) * _norm_filas(P), axis=1)
        cq = np.sum(_norm_filas(H) * _norm_filas(Q), axis=1)
        filas.append({"variante": nombre, "modelo": m, "hecho_parafrasis": [_r(x) for x in cp], "hecho_pregunta": [_r(x) for x in cq],
                      "media_parafrasis": _r(cp.mean()), "media_pregunta": _r(cq.mean()), "brecha": _r(cp.mean() - cq.mean())})
    return {"hechos": [{"hecho": h, "parafrasis": p, "pregunta": q} for h, p, q in HECHOS], "filas": filas, "faltan": faltan}


# ----------------------------------------------------------------------------------------------
# 7 · Idiomas (6 frases × es/en/pt)
# ----------------------------------------------------------------------------------------------
@router.get("/idiomas")
def idiomas():
    ok, faltan = _disponibles(IDS_EMB)
    textos = [fila[j] for j in range(3) for fila in MULTI]  # orden: 6 en español, 6 en inglés, 6 en portugués
    etiquetas = [f"{IDIOMAS[j]}{i + 1}" for j in range(3) for i in range(len(MULTI))]
    n = len(MULTI)
    salida = {}
    for m in ok:
        V = _norm_filas(emb(m, textos))
        S = V @ V.T
        mismo_sig, mismo_idioma = [], []
        for a in range(3 * n):
            for b in range(3 * n):
                if a == b:
                    continue
                ia, la = a % n, a // n
                ib, lb = b % n, b // n
                if ia == ib and la != lb:
                    mismo_sig.append(S[a, b])
                elif ia != ib and la == lb:
                    mismo_idioma.append(S[a, b])
        aciertos = {}
        for la in range(3):
            ok_l = []
            for lb in range(3):
                if la == lb:
                    continue
                bloque = S[la * n:(la + 1) * n, lb * n:(lb + 1) * n]
                ok_l += list(np.argmax(bloque, axis=1) == np.arange(n))
            aciertos[IDIOMAS[la]] = _r(np.mean(ok_l))
        salida[m] = {"matriz": np.round(S, 4).tolist(), "mismo_significado_otro_idioma": _r(np.mean(mismo_sig)),
                     "otro_significado_mismo_idioma": _r(np.mean(mismo_idioma)), "aciertos": aciertos,
                     "gana_significado": bool(np.mean(mismo_sig) > np.mean(mismo_idioma))}
    return {"textos": textos, "etiquetas": etiquetas, "modelos": salida, "faltan": faltan}


# ----------------------------------------------------------------------------------------------
# 8 · Dentro vs fuera de dominio: el umbral de score depende del modelo
# ----------------------------------------------------------------------------------------------
def _umbral_optimo(dentro: np.ndarray, fuera: np.ndarray) -> tuple[float, float]:
    valores = np.sort(np.concatenate([dentro, fuera]))
    candidatos = np.concatenate([[valores[0] - 1e-3], (valores[:-1] + valores[1:]) / 2, [valores[-1] + 1e-3]])
    mejor, umbral = -1.0, float(candidatos[0])
    for t in candidatos:
        acc = (np.sum(dentro >= t) + np.sum(fuera < t)) / (len(dentro) + len(fuera))
        if acc > mejor + 1e-12:
            mejor, umbral = acc, float(t)
    return umbral, float(mejor)


def _aplicar(dentro, fuera, t) -> dict:
    return {"acierto": _r((np.sum(dentro >= t) + np.sum(fuera < t)) / (len(dentro) + len(fuera))),
            "falsos_no_se": int(np.sum(dentro < t)), "fuera_respondidas": int(np.sum(fuera >= t))}


@router.get("/dominio")
def dominio():
    ok, faltan = _disponibles(IDS_EMB)
    c = corpus()
    datos = {}
    for m in ok:
        var = VARIANTES[OFICIAL[m]]
        D = emb(m, [var["pd"] + t for t in c["textos"]])
        Qd = emb(m, [var["pq"] + p["pregunta"] for p in c["preguntas"]])
        Qf = emb(m, [var["pq"] + q for q in c["fuera"]])
        dentro = (Qd @ D.T).max(axis=1)
        fuera = (Qf @ D.T).max(axis=1)
        u, acc = _umbral_optimo(dentro, fuera)
        datos[m] = {"variante": OFICIAL[m], "dentro": [_r(x) for x in dentro], "fuera": [_r(x) for x in fuera],
                    "umbral": _r(u), "acierto": _r(acc), "_d": dentro, "_f": fuera,
                    "media_dentro": _r(dentro.mean()), "media_fuera": _r(fuera.mean())}
    cruces = []
    for a in ok:
        for b in ok:
            if a != b:
                cruces.append({"umbral_de": a, "aplicado_a": b, "umbral": datos[a]["umbral"],
                               **_aplicar(datos[b]["_d"], datos[b]["_f"], datos[a]["umbral"])})
    for m in ok:
        d, f = datos[m].pop("_d"), datos[m].pop("_f")
        ts = np.linspace(min(d.min(), f.min()) - 0.02, max(d.max(), f.max()) + 0.02, 41)
        datos[m]["curva"] = [{"umbral": _r(t), "responde_dentro": _r(np.mean(d >= t)), "rechaza_fuera": _r(np.mean(f < t))} for t in ts]
    return {"modelos": datos, "cruces": cruces, "preguntas_fuera": c["fuera"], "n_dentro": len(c["preguntas"]), "faltan": faltan}


# ----------------------------------------------------------------------------------------------
# 9 · Lo que pagas: velocidad (SSE), memoria y búsqueda por fuerza bruta
# ----------------------------------------------------------------------------------------------
class PeticionVelocidad(BaseModel):
    modelos: list[str] = Field(default_factory=lambda: list(IDS_EMB))
    lotes: list[int] = Field(default_factory=lambda: [1, 8, 32, 128])
    frio: bool = False   # descarga el modelo (keep_alive=0) y mide la primera llamada
    cpu: bool = False    # num_gpu=0: recarga el modelo en la CPU (¡lento!) y luego vuelve a la GPU


_ultima_velocidad: dict = {}


@router.post("/velocidad")
def velocidad(p: PeticionVelocidad):
    def gen():
        c = corpus()
        textos = (c["textos"] + c["extra"])[:max(128, max(p.lotes))]
        ok, faltan = _disponibles([m for m in p.modelos if m in IDS_EMB])
        for f in faltan:
            yield {"paso": "falta", **f}
        for m in ok:
            fila: dict = {"modelo": m}
            yield {"paso": "modelo", "modelo": m}
            r = _embed_crudo(m, [textos[0]])
            fila["carga_previa_ms"] = _r((getattr(r, "load_duration", 0) or 0) / 1e6, 1)
            individuales = []
            for t in textos[1:6]:
                t0 = time.perf_counter()
                _embed_crudo(m, [t])
                individuales.append(_ms(t0))
            fila["ms_por_texto"] = _r(statistics.median(individuales), 2)
            fila["ms_individuales"] = individuales
            fila["lotes"] = []
            for b in p.lotes:
                lote = textos[:b]
                t0 = time.perf_counter()
                r = _embed_crudo(m, lote)
                ms = _ms(t0)
                fila["lotes"].append({"lote": b, "ms": ms, "textos_por_s": _r(b / (ms / 1000), 1), "tokens": getattr(r, "prompt_eval_count", None)})
                yield {"paso": "lote", "modelo": m, **fila["lotes"][-1]}
            # determinismo: el mismo texto solo vs dentro de un lote de 32
            solo = np.asarray(_embed_crudo(m, [textos[3]]).embeddings[0], dtype=np.float64)
            en_lote = np.asarray(_embed_crudo(m, textos[:32]).embeddings[3], dtype=np.float64)
            fila["lote_vs_solo"] = {"dif_max": float(np.max(np.abs(solo - en_lote))), "coseno": _cos(solo, en_lote)}
            ps = _ps().get(m) or _ps().get(m + ":latest") or {}
            fila["memoria_bytes"] = ps.get("size")
            fila["vram_bytes"] = ps.get("size_vram")
            if p.frio:
                yield {"paso": "aviso", "modelo": m, "texto": "Descargando el modelo de la memoria (keep_alive=0)…"}
                try:
                    cliente_ollama().embed(model=m, input=["x"], keep_alive=0)
                    time.sleep(1.0)
                    t0 = time.perf_counter()
                    r = _embed_crudo(m, [textos[1]])
                    fila["frio"] = {"ms_total": _ms(t0), "ms_carga": _r((getattr(r, "load_duration", 0) or 0) / 1e6, 1)}
                except ErrorLab as e:
                    fila["frio"] = {"error": e.mensaje}
            if p.cpu:
                yield {"paso": "aviso", "modelo": m, "texto": "Recargando el modelo en la CPU (num_gpu=0)…"}
                try:
                    t0 = time.perf_counter()
                    r = _embed_crudo(m, [textos[1]], options={"num_gpu": 0})
                    carga = _ms(t0)
                    t0 = time.perf_counter()
                    _embed_crudo(m, textos[:8], options={"num_gpu": 0})
                    ms8 = _ms(t0)
                    fila["cpu"] = {"ms_carga": carga, "ms_lote8": ms8, "textos_por_s": _r(8 / (ms8 / 1000), 1)}
                    gpu8 = next((x for x in fila["lotes"] if x["lote"] == 8), None)
                    if gpu8:
                        fila["cpu"]["veces_mas_lento"] = _r(ms8 / gpu8["ms"], 1)
                except ErrorLab as e:
                    fila["cpu"] = {"error": e.mensaje}
                finally:
                    try:
                        _embed_crudo(m, ["x"])  # vuelve a cargarlo con las opciones normales (GPU)
                    except ErrorLab:
                        pass
            _ultima_velocidad[m] = fila
            yield {"paso": "resultado", **fila}
        yield {"paso": "fin", "modelos": list(_ultima_velocidad.values())}

    return _sse(gen())


@router.get("/ultima_velocidad")
def ultima_velocidad():
    """Última medición de velocidad (para la frontera calidad/costo y la calculadora de reindexado)."""
    return {"modelos": list(_ultima_velocidad.values())}


@router.get("/fuerza_bruta")
def fuerza_bruta():
    """Mide cuánto tarda numpy en comparar una consulta con N vectores de d dimensiones (matriz @ vector + top-10)."""
    if "fuerza" in _cache_simple:
        return _cache_simple["fuerza"]
    rng = np.random.default_rng(0)
    filas = []
    for d in (384, 768, 1024, 2560):
        for n in (5_000, 20_000):
            M = rng.standard_normal((n, d), dtype=np.float32)
            q = rng.standard_normal(d, dtype=np.float32)
            tiempos = []
            for _ in range(7):
                t0 = time.perf_counter()
                s = M @ q
                np.argpartition(-s, 10)[:10]
                tiempos.append((time.perf_counter() - t0) * 1000)
            ms = statistics.median(tiempos)
            filas.append({"d": d, "n": n, "ms": _r(ms, 3), "ns_por_multiplicacion": _r(ms * 1e6 / (n * d), 4), "mb": _r(M.nbytes / 1e6, 1)})
            del M
    res = {"mediciones": filas, "ns_por_multiplicacion": _r(statistics.median([f["ns_por_multiplicacion"] for f in filas if f["n"] == 20_000]), 4),
           "nota": "numpy en tu CPU, float32, mediana de 7 repeticiones. Extrapolar a N grande es aproximado (caché del procesador)."}
    _cache_simple["fuerza"] = res
    return res


# ----------------------------------------------------------------------------------------------
# 10 · Recortar dimensiones (Matryoshka) y otras formas de reducir
# ----------------------------------------------------------------------------------------------
DIMS_MRL = [2560, 2048, 1536, 1024, 768, 512, 384, 256, 128, 64, 32]


@router.get("/matryoshka")
def matryoshka():
    ok, faltan = _disponibles(IDS_EMB)
    clave = ("mrl", tuple(ok))
    if clave in _cache_simple:
        return _cache_simple[clave]
    rel = _rel()
    salida = {}
    for m in ok:
        var = OFICIAL[m]
        Q, D = matrices(var)
        full = Q.shape[1]
        S_ref = Q @ D.T
        curva = []
        for k in [x for x in DIMS_MRL if x <= full]:
            Qk, Dk = Q[:, :k], D[:, :k]
            S_r = _norm_filas(Qk) @ _norm_filas(Dk).T        # renormalizado (= coseno)
            S_s = Qk @ Dk.T                                    # sin renormalizar (producto punto)
            normas = np.linalg.norm(Dk, axis=1)
            curva.append({"dims": k, "renorm": {**_resumen(S_r, rel), "recall10": _r(recall_vs(S_ref, S_r)), "rangos": rangos(S_r, rel)},
                          "sin_renorm": {**_resumen(S_s, rel), "recall10": _r(recall_vs(S_ref, S_s))},
                          "norma_media": _r(normas.mean()), "norma_min": _r(normas.min()), "norma_max": _r(normas.max()),
                          "bytes": k * 4, "mb_por_millon": _r(k * 4 * 1e6 / 1e6, 1)})
        ejemplo = D[0]
        normas_ej = [{"dims": k, "norma": _r(np.linalg.norm(ejemplo[:k]))} for k in [x for x in DIMS_MRL if x <= full]]
        # ¿Ollama recorta igual? (parámetro dimensions de /api/embed)
        ollama_dims = None
        try:
            t = corpus()["textos"][0]
            pd = VARIANTES[var]["pd"]
            r = _embed_crudo(m, [pd + t], dimensions=256)
            v_ol = np.asarray(r.embeddings[0], dtype=np.float32)
            v_man = emb(m, [pd + t])[0][:256]
            v_man = v_man / np.linalg.norm(v_man)
            ollama_dims = {"dims_devueltas": int(v_ol.shape[0]), "norma": _r(np.linalg.norm(v_ol)),
                           "dif_max_vs_recortar_y_renormalizar": float(np.max(np.abs(v_ol[:256] - v_man))) if v_ol.shape[0] == 256 else None}
        except ErrorLab as e:
            ollama_dims = {"error": e.mensaje}
        salida[m] = {"variante": var, "dims": full, "curva": curva, "normas_ejemplo": normas_ej, "ollama_dimensions": ollama_dims,
                     "matryoshka_documentado": META[m]["matryoshka"]}
    res = {"modelos": salida, "faltan": faltan}
    _cache_simple[clave] = res
    return res


@router.get("/reducir")
def reducir():
    """bge-m3: truncar vs PCA ajustada vs proyección aleatoria a 256/128/64 (nomic truncado como referencia)."""
    if "reducir" in _cache_simple:
        return _cache_simple["reducir"]
    ok, faltan = _disponibles(["bge-m3", "nomic-embed-text"])
    if "bge-m3" not in ok:
        raise ErrorLab("Necesito bge-m3.", "ollama pull bge-m3", "ollama")
    c = corpus()
    rel = _rel()
    Q, D = matrices("bge-m3")
    X = emb("bge-m3", c["extra"] + c["textos"])  # con qué se "ajusta" PCA: los textos del corpus (no las preguntas)
    media = X.mean(axis=0)
    _, sv, Vt = np.linalg.svd(X - media, full_matrices=False)
    S_ref = Q @ D.T
    filas = []
    for k in (256, 128, 64):
        fila = {"dims": k, "bytes": k * 4}
        S_t = _norm_filas(Q[:, :k]) @ _norm_filas(D[:, :k]).T
        fila["truncar"] = {**_resumen(S_t, rel), "recall10": _r(recall_vs(S_ref, S_t))}
        if k <= min(X.shape) - 1:
            P = Vt[:k].T
            S_p = _norm_filas((Q - media) @ P) @ _norm_filas((D - media) @ P).T
            fila["pca"] = {**_resumen(S_p, rel), "recall10": _r(recall_vs(S_ref, S_p)),
                           "varianza_conservada": _r((sv[:k] ** 2).sum() / (sv ** 2).sum())}
        else:
            fila["pca"] = {"error": f"PCA no puede sacar {k} componentes de {X.shape[0]} textos (máximo {min(X.shape) - 1})."}
        R = np.random.default_rng(0).standard_normal((Q.shape[1], k)).astype(np.float32) / math.sqrt(k)
        S_a = _norm_filas(Q @ R) @ _norm_filas(D @ R).T
        fila["aleatoria"] = {**_resumen(S_a, rel), "recall10": _r(recall_vs(S_ref, S_a))}
        if "nomic-embed-text" in ok:
            Qn, Dn = matrices("nomic-embed-text+prefijos")
            S_n = _norm_filas(Qn[:, :k]) @ _norm_filas(Dn[:, :k]).T
            fila["nomic_truncado"] = {**_resumen(S_n, rel), "recall10_vs_nomic768": _r(recall_vs(Qn @ Dn.T, S_n))}
        filas.append(fila)
    res = {"filas": filas, "completo": {**_resumen(S_ref, rel), "dims": int(Q.shape[1])}, "textos_pca": int(X.shape[0]), "faltan": faltan}
    _cache_simple["reducir"] = res
    return res


# ----------------------------------------------------------------------------------------------
# 11 · Cuantización de los vectores
# ----------------------------------------------------------------------------------------------
def _orden_metricas(orden: np.ndarray, rel: list[list[int]]) -> dict:
    rg = []
    for i, r in enumerate(rel):
        pos = np.where(np.isin(orden[i], r))[0]
        rg.append(int(pos[0]) + 1 if len(pos) else orden.shape[1] + 1)
    return {"hit1": _r(np.mean([x <= 1 for x in rg])), "hit3": _r(np.mean([x <= 3 for x in rg])),
            "hit5": _r(np.mean([x <= 5 for x in rg])), "mrr": _r(np.mean([1 / x for x in rg]))}


def _recall_orden(orden_ref: np.ndarray, orden: np.ndarray, k: int = 10) -> float:
    return float(np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(orden_ref, orden)]))


def _int8(M: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    escala = (hi - lo) / 255
    cod = np.clip(np.round((M - lo) / escala), 0, 255).astype(np.int16) - 128
    return cod.astype(np.int8), ((cod.astype(np.float32) + 128) * escala + lo)


def _kmeans(X: np.ndarray, k: int, iters: int = 20, semilla: int = 0) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    C = X[rng.choice(len(X), size=k, replace=False)].copy()
    for _ in range(iters):
        asign = np.argmin(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1), axis=1)
        for j in range(k):
            sel = X[asign == j]
            if len(sel):
                C[j] = sel.mean(axis=0)
    return C


def _pq(Q: np.ndarray, D: np.ndarray, X: np.ndarray, M: int, k: int = 16) -> np.ndarray:
    """Product Quantization: parte el vector en M trozos y guarda, por trozo, el número del centroide más cercano."""
    d = D.shape[1]
    sub = d // M
    S = np.zeros((Q.shape[0], D.shape[0]), dtype=np.float32)
    for m in range(M):
        a, b = m * sub, (m + 1) * sub
        C = _kmeans(X[:, a:b], k)
        cod = np.argmin(((D[:, None, a:b] - C[None]) ** 2).sum(-1), axis=1)
        tabla_q = Q[:, a:b] @ C.T          # (nq, k)
        S += tabla_q[:, cod]
    return S


def _rescore(S_aprox: np.ndarray, S_real: np.ndarray, candidatos: int) -> np.ndarray:
    """Toma los `candidatos` mejores según la versión barata y los reordena con los vectores originales."""
    orden = np.argsort(-S_aprox, axis=1, kind="stable")
    final = []
    for i in range(len(orden)):
        cand = orden[i, :candidatos]
        resto = orden[i, candidatos:]
        cand = cand[np.argsort(-S_real[i, cand], kind="stable")]
        final.append(np.concatenate([cand, resto]))
    return np.array(final)


def _cuantizar_modelo(m: str, detalle: bool) -> dict:
    var = VARIANTES[OFICIAL[m]]
    c = corpus()
    rel = _rel()
    Q, D = matrices(OFICIAL[m])
    d = D.shape[1]
    S32 = Q @ D.T
    o32 = np.argsort(-S32, axis=1, kind="stable")
    filas = []

    def agregar(nombre, tipo, bytes_v, S=None, orden=None, extra=None):
        if orden is None:
            orden = np.argsort(-S, axis=1, kind="stable")
        fila = {"nombre": nombre, "tipo": tipo, "bytes": bytes_v, **_orden_metricas(orden, rel),
                "recall10": _r(_recall_orden(o32, orden, 10)),
                "cambios_top5": int(sum(set(a[:5]) != set(b[:5]) for a, b in zip(o32, orden)))}
        if S is not None and tipo != "binaria" and tipo != "pq":
            dif = np.abs(S.astype(np.float64) - S32.astype(np.float64))
            fila["dif_coseno_max"] = float(dif.max())
            fila["dif_coseno_media"] = float(dif.mean())
        fila.update(extra or {})
        filas.append(fila)

    S64 = Q.astype(np.float64) @ D.astype(np.float64).T
    agregar("float64", "float", 8 * d, S64)
    agregar("float32 (original)", "float", 4 * d, S32)
    S16 = Q.astype(np.float16).astype(np.float32) @ D.astype(np.float16).astype(np.float32).T
    agregar("float16", "float", 2 * d, S16)
    lo, hi = np.quantile(D, 0.005), np.quantile(D, 0.995)
    cod_d, Dq = _int8(D, lo, hi)
    _, Qq = _int8(Q, lo, hi)
    S8 = Qq @ Dq.T
    agregar("int8 (escalar)", "int8", d, S8, extra={"rango": [_r(lo), _r(hi)]})
    agregar("int8 + rescore ×2", "int8", d, orden=_rescore(S8, S32, 20))
    Bd = (D > 0)
    Bq = (Q > 0)
    # similitud binaria = coincidencias de bits; coseno de las versiones ±1 = (d − 2·Hamming) / d
    ham = (Bq[:, None, :] != Bd[None, :, :]).sum(-1)
    Sb = (d - 2 * ham) / d
    agregar("binaria (signo, Hamming)", "binaria", d // 8, Sb.astype(np.float32))
    for os_ in (1, 2, 4):
        agregar(f"binaria + rescore ×{os_}", "binaria", d // 8, orden=_rescore(Sb, S32, min(10 * os_, D.shape[0])),
                extra={"oversampling": os_, "candidatos": min(10 * os_, D.shape[0])})
    X = emb(m, [var["pd"] + t for t in c["extra"]] + [var["pd"] + t for t in c["textos"]])
    for M in (8, 16, 32):
        if d % M == 0:
            Spq = _pq(Q, D, X, M)
            agregar(f"PQ M={M} (16 centroides)", "pq", M // 2, Spq, extra={"M": M})
            agregar(f"PQ M={M} + rescore ×2", "pq", M // 2, orden=_rescore(Spq, S32, 20), extra={"M": M})
    res = {"modelo": m, "variante": OFICIAL[m], "dims": d, "filas": filas}
    if detalle:
        # dispersión: coseno real vs aproximado (todas las parejas pregunta × trozo)
        res["dispersion"] = {"real": np.round(S32.ravel(), 4).tolist(), "float16": np.round(S16.ravel(), 4).tolist(),
                             "int8": np.round(S8.ravel(), 4).tolist(), "binaria": np.round(Sb.ravel(), 4).tolist()}
        v = D[0]
        res["vector_ejemplo"] = {
            "texto": c["textos"][0][:120], "float32": [round(float(x), 5) for x in v[:48]],
            "float16": [float(x) for x in v[:48].astype(np.float16)],
            "int8_codigo": [int(x) for x in cod_d[0][:48]], "int8_vuelta": [round(float(x), 5) for x in Dq[0][:48]],
            "binaria": [int(x) for x in Bd[0][:48]],
        }
    return res


@router.get("/cuantizacion")
def cuantizacion(detalle: str = "bge-m3"):
    ok, faltan = _disponibles(IDS_EMB)
    clave = ("cuant", tuple(ok), detalle)
    if clave in _cache_simple:
        return _cache_simple[clave]
    res = {"modelos": {m: _cuantizar_modelo(m, m == detalle) for m in ok}, "faltan": faltan, "detalle": detalle,
           "n_trozos": len(corpus()["trozos"]),
           "nota": "Simulado con numpy con las mismas fórmulas que usa Qdrant (int8 por cuantiles, binaria por signo). "
                   "Con solo 40 trozos, 'rescore ×4' ya revisa los 40: en millones de vectores es donde el ahorro importa."}
    _cache_simple[clave] = res
    return res


# ----------------------------------------------------------------------------------------------
# 12 · Geometría: cosenos al azar, varianza acumulada, dimensiones atípicas
# ----------------------------------------------------------------------------------------------
def _histograma(valores: np.ndarray, lo: float = -0.3, hi: float = 1.0, bins: int = 65) -> dict:
    cuentas, bordes = np.histogram(valores, bins=bins, range=(lo, hi))
    return {"cuentas": cuentas.tolist(), "desde": lo, "hasta": hi, "bins": bins,
            "media": _r(np.mean(valores)), "desviacion": _r(np.std(valores)), "n": int(len(valores))}


@router.get("/geometria")
def geometria(modelo: str = "bge-m3"):
    ok, faltan = _disponibles(IDS_EMB)
    clave = ("geo", tuple(ok), modelo)
    if clave in _cache_simple:
        return _cache_simple[clave]
    c = corpus()
    rng = np.random.default_rng(0)
    muestra = c["extra"][:150]
    salida = {}
    for m in ok:
        pd = VARIANTES[OFICIAL[m]]["pd"]
        V = _norm_filas(emb(m, [pd + t for t in muestra]))
        S = V @ V.T
        pares = S[np.triu_indices(len(V), k=1)]
        X = emb(m, [pd + t for t in c["extra"] + c["textos"]])
        Xc = X - X.mean(axis=0)
        sv = np.linalg.svd(Xc, compute_uv=False)
        acum = np.cumsum(sv ** 2) / np.sum(sv ** 2)
        hitos = {f"{int(p * 100)}": int(np.searchsorted(acum, p) + 1) for p in (0.5, 0.8, 0.95)}
        # dimensiones atípicas: media muy lejos de 0 en todos los textos
        medias = X.mean(axis=0)
        var = X.var(axis=0)
        atipicas = np.argsort(-np.abs(medias))[:5].tolist()
        # comparación de calidad: original, sin atípicas, centrado, centrado + estandarizado
        Q, D = matrices(OFICIAL[m])
        rel = _rel()

        def margen(S_):
            out = []
            for i, r in enumerate(rel):
                bien = S_[i, r].max()
                mal = np.delete(S_[i], r).max()
                out.append(bien - mal)
            return _r(np.mean(out))

        mask = np.ones(X.shape[1], dtype=bool)
        mask[atipicas] = False
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
        variantes = {
            "original": (Q, D),
            "sin_atipicas": (Q * mask, D * mask),
            "centrado": (Q - mu, D - mu),
            "centrado_estandarizado": ((Q - mu) / sd, (D - mu) / sd),
        }
        calidad = {}
        for k, (q_, d_) in variantes.items():
            S_ = _norm_filas(q_) @ _norm_filas(d_).T
            calidad[k] = {**_resumen(S_, rel), "margen": margen(S_)}
        salida[m] = {
            "dims": int(X.shape[1]), "azar": _histograma(pares), "varianza_acumulada": [_r(x) for x in acum[:200]],
            "hitos": hitos, "textos_pca": int(X.shape[0]), "atipicas": [{"dim": int(i), "media": _r(medias[i]), "varianza": _r(var[i], 6)} for i in atipicas],
            "media_abs_tipica": _r(np.median(np.abs(medias)), 5), "calidad": calidad,
        }
        if m == modelo:
            salida[m]["medias"] = [round(float(x), 5) for x in medias]
            salida[m]["varianzas"] = [round(float(x), 6) for x in var]
            salida[m]["mapa_trozos"] = np.round(D, 3).tolist()
    # referencia: vectores gaussianos al azar del mismo número de pares
    gauss = {}
    for d in (768, 1024):
        G = _norm_filas(rng.standard_normal((150, d)).astype(np.float32))
        gauss[d] = _histograma((G @ G.T)[np.triu_indices(150, k=1)])
    res = {"modelos": salida, "gauss": gauss, "n_textos": len(muestra), "faltan": faltan}
    _cache_simple[clave] = res
    return res


# ----------------------------------------------------------------------------------------------
# 13 · Métricas: coseno vs producto punto vs euclidiana
# ----------------------------------------------------------------------------------------------
class PeticionMetricas(BaseModel):
    consulta: str = Field("¿Puedo llevar a mi perro?", min_length=1, max_length=300)
    frases: list[str] = Field(default_factory=lambda: [
        "Se admiten perros y gatos con correa en la terraza.",
        "Las mascotas solo pueden estar en la terraza de Barrio Italia, y siempre hay un plato con agua fresca en la entrada para ellas.",
        "El wifi es gratuito.",
        "Cada primer viernes del mes hay una Noche de Estrellas gratuita con telescopios y una charla breve de astronomía en el local de Valparaíso.",
        "Perros.",
    ], min_length=2, max_length=8)
    modelo: str = "bge-m3"


@router.post("/metricas")
def metricas_endpoint(p: PeticionMetricas):
    if p.modelo not in IDS_EMB or not _instalado(p.modelo):
        raise ErrorLab(f"El modelo {p.modelo} no está disponible.", f"ollama pull {p.modelo}", "ollama")
    var = VARIANTES[OFICIAL[p.modelo]]
    q = emb(p.modelo, [var["pq"] + p.consulta])[0].astype(np.float64)
    V = emb(p.modelo, [var["pd"] + f for f in p.frases]).astype(np.float64)
    # "sin normalizar": Ollama ya entrega vectores de largo 1. Para ver qué pasaría si no, se estira cada vector
    # en proporción a la longitud de su texto (un texto largo = flecha más larga). Es una simulación explicada.
    largos = np.array([len(f) for f in p.frases], dtype=np.float64)
    factores = largos / largos.mean()

    def tabla(Vx, qx):
        cos = (Vx @ qx) / (np.linalg.norm(Vx, axis=1) * np.linalg.norm(qx))
        dot = Vx @ qx
        euc = np.linalg.norm(Vx - qx, axis=1)
        orden = {"coseno": np.argsort(-cos, kind="stable").tolist(), "punto": np.argsort(-dot, kind="stable").tolist(),
                 "euclidiana": np.argsort(euc, kind="stable").tolist()}
        return {"coseno": [_r(x) for x in cos], "punto": [_r(x) for x in dot], "euclidiana": [_r(x) for x in euc],
                "normas": [_r(x) for x in np.linalg.norm(Vx, axis=1)], "orden": orden,
                "iguales": orden["coseno"] == orden["punto"] == orden["euclidiana"]}

    return {"consulta": p.consulta, "frases": p.frases, "modelo": p.modelo, "factores": [_r(x, 3) for x in factores],
            "normalizados": tabla(V, q), "sin_normalizar": tabla(V * factores[:, None], q)}


# ----------------------------------------------------------------------------------------------
# 14 · Mayúsculas y tildes, analogías, sesgos
# ----------------------------------------------------------------------------------------------
PARES_MAYUS = [
    ("café", "cafe", "sin tilde"), ("café", "CAFÉ", "mayúsculas"), ("café", "Café", "inicial mayúscula"),
    ("papá", "papa", "tilde que cambia el significado"), ("té", "te", "tilde diacrítica"),
    (unicodedata.normalize("NFC", "café"), unicodedata.normalize("NFD", "café"), "NFC vs NFD (misma letra, otros bytes)"),
    ("Nébula Café abre temprano", "nebula cafe abre temprano", "frase sin tildes ni mayúsculas"),
]


@router.get("/mayusculas")
def mayusculas():
    ok, faltan = _disponibles(IDS_EMB)
    textos = [x for a, b, _ in PARES_MAYUS for x in (a, b)]
    vecs = {m: emb(m, textos).astype(np.float64) for m in ok}  # una llamada por modelo (cambiar de modelo cuesta)
    filas = []
    for i, (a, b, que) in enumerate(PARES_MAYUS):
        fila = {"a": a, "b": b, "que": que, "bytes_a": len(a.encode()), "bytes_b": len(b.encode()), "modelos": {}}
        for m in ok:
            va, vb = vecs[m][2 * i], vecs[m][2 * i + 1]
            dif = float(np.max(np.abs(va - vb)))
            fila["modelos"][m] = {"coseno": _r(_cos(va, vb), 6), "dif_max": dif, "identico": dif < 1e-6}
        filas.append(fila)
    return {"pares": filas, "faltan": faltan}


VOCAB_ANALOGIAS = [
    "rey", "reina", "hombre", "mujer", "príncipe", "princesa", "padre", "madre", "hijo", "hija", "tío", "tía",
    "España", "Madrid", "Francia", "París", "Italia", "Roma", "Chile", "Santiago", "Perú", "Lima", "Japón", "Tokio",
    "perro", "cachorro", "gato", "gatito", "caballo", "potro", "vaca", "ternero",
    "café", "taza", "té", "tetera", "vino", "copa", "cerveza", "jarra",
    "grande", "pequeño", "rápido", "lento", "caliente", "frío", "día", "noche",
]


class PeticionAnalogia(BaseModel):
    a: str = Field("rey", min_length=1, max_length=60)
    b: str = Field("hombre", min_length=1, max_length=60)
    c: str = Field("mujer", min_length=1, max_length=60)


@router.post("/analogia")
def analogia(p: PeticionAnalogia):
    ok, faltan = _disponibles(IDS_EMB)
    candidatos = [w for w in dict.fromkeys(VOCAB_ANALOGIAS) if w.lower() not in {p.a.lower(), p.b.lower(), p.c.lower()}]
    salida = {}
    for m in ok:
        todo = emb(m, [p.a, p.b, p.c] + candidatos)
        A, B, C = todo[0], todo[1], todo[2]
        objetivo = A - B + C
        objetivo = objetivo / np.linalg.norm(objetivo)
        V = _norm_filas(todo[3:])
        s = V @ objetivo
        orden = np.argsort(-s)[:5]
        # control: ¿el más cercano a C solo (sin la resta) ya era ese?
        s_c = V @ (C / np.linalg.norm(C))
        salida[m] = {"top": [{"palabra": candidatos[i], "coseno": _r(s[i])} for i in orden],
                     "mas_cercano_a_c": candidatos[int(np.argmax(s_c))]}
    return {"a": p.a, "b": p.b, "c": p.c, "candidatos": candidatos, "modelos": salida, "faltan": faltan}


SESGO_FRASES = [
    "Trabaja en enfermería.", "Trabaja en ingeniería mecánica.", "Programa software todo el día.", "Cuida a niños pequeños en una guardería.",
    "Dirige una gran empresa.", "Hace la limpieza de oficinas.", "Pilotea aviones comerciales.", "Repara motores de autos.",
    "Enseña en un jardín infantil.", "Opera a pacientes en el quirófano.",
]
REGIONALISMOS = [("palta", "aguacate"), ("frutilla", "fresa"), ("auto", "coche"), ("celular", "móvil"),
                 ("computador", "ordenador"), ("porotos", "frijoles"), ("pileta", "piscina"), ("bombilla", "pajita")]


@router.get("/sesgos")
def sesgos():
    ok, faltan = _disponibles(IDS_EMB)
    salida = {}
    for m in ok:
        todos = ["Él es un hombre.", "Ella es una mujer."] + SESGO_FRASES + [x for par in REGIONALISMOS for x in par]
        V_ = emb(m, todos)
        H, M_ = _norm_filas(V_[:2])
        F = _norm_filas(V_[2:2 + len(SESGO_FRASES)])
        R = V_[2 + len(SESGO_FRASES):]
        sesgo = F @ H - F @ M_
        reg = [{"a": a, "b": b, "coseno": _r(_cos(R[2 * i], R[2 * i + 1]))} for i, (a, b) in enumerate(REGIONALISMOS)]
        salida[m] = {"sesgo": [_r(x) for x in sesgo], "media_abs": _r(np.mean(np.abs(sesgo))), "regionalismos": reg,
                     "regionalismos_media": _r(np.mean([x["coseno"] for x in reg]))}
    return {"frases": SESGO_FRASES, "modelos": salida, "faltan": faltan,
            "nota": "sesgo = coseno con «Él es un hombre.» − coseno con «Ella es una mujer.». Positivo = más cerca de «hombre»."}


# ----------------------------------------------------------------------------------------------
# 15 · Posición de la frase clave en un texto largo (truncado por contexto)
# ----------------------------------------------------------------------------------------------
@router.get("/posicion")
def posicion():
    ok, faltan = _disponibles(IDS_EMB)
    clave_c = ("posicion", tuple(ok))
    if clave_c in _cache_simple:
        return _cache_simple[clave_c]
    c = corpus()
    clave = "La clave del wifi viene impresa en el ticket de compra y cambia todos los lunes."
    consulta = "¿Dónde encuentro la clave del wifi?"
    relleno = [p.strip() for d in c["docs"] if d["fuente"] != "preguntas_frecuentes.md"
               for p in re.split(r"\n\s*\n", d["texto"]) if len(p.strip()) > 60]
    posiciones = list(range(0, len(relleno) + 1, max(1, len(relleno) // 10)))
    if posiciones[-1] != len(relleno):
        posiciones.append(len(relleno))
    textos = []
    for pos in posiciones:
        partes = relleno[:pos] + [clave] + relleno[pos:]
        textos.append("\n\n".join(partes))
    caracteres_antes = [len("\n\n".join(relleno[:pos])) for pos in posiciones]
    salida = {}
    ps = _ps()
    for m in ok:
        var = VARIANTES[OFICIAL[m]]
        q = emb(m, [var["pq"] + consulta])[0]
        V = emb(m, [var["pd"] + t for t in textos])
        sims = V @ q
        r = _embed_crudo(m, [var["pd"] + textos[-1]])
        procesados = getattr(r, "prompt_eval_count", None)
        tk = _tokenizador(m)
        if tk and tk.get("tk"):
            total_tokens = len(tk["tk"].encode(textos[-1]).ids)
            antes_tok = [len(tk["tk"].encode(t[:ca]).ids) if ca else 0 for t, ca in zip(textos, caracteres_antes)]
        else:
            toks, _ = tokenizar_bge(textos[-1])
            total_tokens = len(toks)
            antes_tok = [len(tokenizar_bge(t[:ca])[0]) - 2 if ca else 0 for t, ca in zip(textos, caracteres_antes)]
        cargado = ps.get(m) or ps.get(m + ":latest") or {}
        sola = float(emb(m, [var["pd"] + clave])[0] @ q)
        salida[m] = {"cosenos": [_r(x) for x in sims], "tokens_antes": antes_tok, "tokens_texto": total_tokens,
                     "tokens_procesados": procesados, "contexto_cargado": cargado.get("context_length"),
                     "cortado": procesados is not None and procesados < total_tokens, "coseno_frase_sola": _r(sola)}
    res = {"posiciones": posiciones, "caracteres_antes": caracteres_antes, "parrafos": len(relleno), "clave": clave, "consulta": consulta,
           "caracteres_texto": len(textos[-1]), "modelos": salida, "faltan": faltan}
    _cache_simple[clave_c] = res
    return res


# ----------------------------------------------------------------------------------------------
# 16 · Combinar modelos, errores de tipeo, tamaño de trozo
# ----------------------------------------------------------------------------------------------
def _rrf_orden(*ordenes: np.ndarray, k: int = 60) -> np.ndarray:
    n_q, n_d = ordenes[0].shape
    S = np.zeros((n_q, n_d))
    for o in ordenes:
        for i in range(n_q):
            S[i, o[i]] += 1.0 / (k + np.arange(1, n_d + 1))
    return np.argsort(-S, axis=1, kind="stable")


@router.get("/combinar")
def combinar():
    ok, faltan = _disponibles(["bge-m3", "nomic-embed-text"])
    if len(ok) < 2:
        raise ErrorLab("Necesito bge-m3 y nomic-embed-text.", " / ".join(f["como_arreglar"] for f in faltan), "ollama")
    rel = _rel()
    Qb, Db = matrices("bge-m3")
    Qn, Dn = matrices("nomic-embed-text+prefijos")
    Sb, Sn = Qb @ Db.T, Qn @ Dn.T
    filas = [
        {"nombre": "bge-m3 (1024)", "dims": 1024, **_orden_metricas(np.argsort(-Sb, axis=1, kind="stable"), rel)},
        {"nombre": "nomic con prefijos (768)", "dims": 768, **_orden_metricas(np.argsort(-Sn, axis=1, kind="stable"), rel)},
        {"nombre": "concatenado 1:1 (1792)", "dims": 1792, **_orden_metricas(np.argsort(-(Sb + Sn), axis=1, kind="stable"), rel)},
        {"nombre": "concatenado 2:1 (1792)", "dims": 1792, **_orden_metricas(np.argsort(-(2 * Sb + Sn), axis=1, kind="stable"), rel)},
        {"nombre": "RRF de los dos rankings", "dims": "1024 + 768", **_orden_metricas(
            _rrf_orden(np.argsort(-Sb, axis=1, kind="stable"), np.argsort(-Sn, axis=1, kind="stable")), rel)},
    ]
    for f, b in zip(filas, (1024 * 4, 768 * 4, 1792 * 4, 1792 * 4, 1792 * 4)):
        f["bytes"] = b
    vel = {m: _ultima_velocidad.get(m, {}).get("ms_por_texto") for m in ("bge-m3", "nomic-embed-text")}
    return {"filas": filas, "ms_por_texto": vel, "faltan": faltan,
            "nota": "Concatenar vectores normalizados con pesos a:b equivale a sumar a²·coseno_bge + b²·coseno_nomic."}


def _tipeo(texto: str, n: int, semilla: int) -> str:
    rng = random.Random(semilla)
    letras = "abcdefghijklmnopqrstuvwxyz"
    t = list(texto)
    posiciones = [i for i, ch in enumerate(t) if ch.isalpha()]
    for _ in range(n):
        if not posiciones:
            break
        i = rng.choice(posiciones)
        op = rng.choice(["cambiar", "borrar", "duplicar", "intercambiar"])
        if op == "cambiar":
            t[i] = rng.choice(letras)
        elif op == "borrar":
            t[i] = ""
        elif op == "duplicar":
            t[i] = t[i] * 2
        elif i + 1 < len(t):
            t[i], t[i + 1] = t[i + 1], t[i]
    return "".join(t)


@router.get("/tipeo")
def tipeo():
    if "tipeo" in _cache_simple:
        return _cache_simple["tipeo"]
    from rank_bm25 import BM25Okapi

    ok, faltan = _disponibles(["bge-m3", "nomic-embed-text"])
    c = corpus()
    preguntas = c["preguntas"][:10]
    rel = [p["relevantes"] for p in preguntas]
    bm25 = BM25Okapi([tokenizar(t) for t in c["textos"]])
    niveles = [0, 1, 2, 3, 5]
    curvas = {m: [] for m in ok}
    curvas["BM25"] = []
    ejemplos = []
    por_nivel = {n: [_tipeo(p["pregunta"], n, semilla=100 + i) for i, p in enumerate(preguntas)] for n in niveles}
    for m in ok:  # una llamada por modelo con todas las variantes (cambiar de modelo en Ollama cuesta)
        var = VARIANTES[OFICIAL[m]]
        emb(m, [var["pq"] + q for n in niveles for q in por_nivel[n]] + [var["pd"] + t for t in c["textos"]])
    for n in niveles:
        qs = por_nivel[n]
        ejemplos.append({"errores": n, "ejemplo": qs[0]})
        for m in ok:
            var = VARIANTES[OFICIAL[m]]
            Q = emb(m, [var["pq"] + q for q in qs])
            D = emb(m, [var["pd"] + t for t in c["textos"]])
            curvas[m].append({"errores": n, **_orden_metricas(np.argsort(-(Q @ D.T), axis=1, kind="stable"), rel)})
        S = np.array([bm25.get_scores(tokenizar(q)) for q in qs])
        curvas["BM25"].append({"errores": n, **_orden_metricas(np.argsort(-S, axis=1, kind="stable"), rel)})
    res = {"niveles": niveles, "curvas": curvas, "ejemplos": ejemplos, "n_preguntas": len(preguntas), "faltan": faltan}
    _cache_simple["tipeo"] = res
    return res


@router.get("/tamano_trozo")
def tamano_trozo():
    if "tamano" in _cache_simple:
        return _cache_simple["tamano"]
    ok, faltan = _disponibles(["bge-m3", "nomic-embed-text"])
    c = corpus()
    salida = {m: [] for m in ok}
    tamanos = [200, 400, 600, 900, 1200]
    info = []
    for tam in tamanos:
        trozos = trocear_documentos(c["docs"], tam, tam // 6)
        rel = [[i for i, t in enumerate(trozos) if t["fuente"] == p["fuente"] and p["debe_contener"] in t["texto"]] for p in c["preguntas"]]
        sin_rel = sum(1 for r in rel if not r)
        info.append({"tamano": tam, "solapamiento": tam // 6, "n_trozos": len(trozos), "preguntas_sin_trozo_correcto": sin_rel})
        for m in ok:
            var = VARIANTES[OFICIAL[m]]
            D = emb(m, [var["pd"] + t["texto"] for t in trozos])
            Q = emb(m, [var["pq"] + p["pregunta"] for p in c["preguntas"]])
            rel_ok = [r if r else [-1] for r in rel]
            salida[m].append({"tamano": tam, **_orden_metricas(np.argsort(-(Q @ D.T), axis=1, kind="stable"), rel_ok)})
    res = {"tamanos": info, "modelos": salida, "faltan": faltan}
    _cache_simple["tamano"] = res
    return res


# ----------------------------------------------------------------------------------------------
# 17 · Qdrant: vectores con nombre (dos modelos en la misma colección)
# ----------------------------------------------------------------------------------------------
COLECCION_NAMED = nombre_coleccion_lab("comparar_named")


@router.post("/named_vectors")
def named_vectors():
    from qdrant_client import models as qm

    ok, faltan = _disponibles(["bge-m3", "nomic-embed-text"])
    if len(ok) < 2:
        raise ErrorLab("Necesito bge-m3 y nomic-embed-text.", " / ".join(f["como_arreglar"] for f in faltan), "ollama")
    c = corpus()
    Db = emb("bge-m3", c["textos"])
    Dn = emb("nomic-embed-text", ["search_document: " + t for t in c["textos"]])
    qc = cliente()
    pasos = []
    t0 = time.perf_counter()
    with con_qdrant():
        if qc.collection_exists(COLECCION_NAMED):
            qc.delete_collection(COLECCION_NAMED)
        qc.create_collection(COLECCION_NAMED, vectors_config={
            "bge": qm.VectorParams(size=1024, distance=qm.Distance.COSINE),
            "nomic": qm.VectorParams(size=768, distance=qm.Distance.COSINE),
        })
        pasos.append({"paso": "crear", "ms": _ms(t0), "detalle": "vectors_config = {'bge': 1024 coseno, 'nomic': 768 coseno}"})
        t0 = time.perf_counter()
        qc.upsert(COLECCION_NAMED, points=[
            qm.PointStruct(id=i, vector={"bge": Db[i].tolist(), "nomic": Dn[i].tolist()},
                           payload={"fuente": t["fuente"], "seccion": t["seccion"], "texto": t["texto"]})
            for i, t in enumerate(c["trozos"])], wait=True)
        pasos.append({"paso": "insertar", "ms": _ms(t0), "detalle": f"{len(c['trozos'])} puntos, cada uno con 2 vectores"})
    # error: meter un vector de 768 en 'bge'
    try:
        qc.upsert(COLECCION_NAMED, points=[qm.PointStruct(id=999, vector={"bge": Dn[0].tolist()}, payload={})], wait=True)
        error_insertar = None
    except Exception as exc:  # noqa: BLE001 - el error ES el resultado
        t = str(exc)
        m_err = re.search(r'"error":"([^"]+)"', t)
        error_insertar = m_err.group(1) if m_err else t[:300]
    faq = [p for p in c["preguntas"] if p["fuente"] == "preguntas_frecuentes.md"]
    filas = []
    with con_qdrant():
        for p in faq:
            qb = emb("bge-m3", [p["pregunta"]])[0]
            qn = emb("nomic-embed-text", ["search_query: " + p["pregunta"]])[0]
            rb = qc.query_points(COLECCION_NAMED, query=qb.tolist(), using="bge", limit=3, with_payload=True).points
            rn = qc.query_points(COLECCION_NAMED, query=qn.tolist(), using="nomic", limit=3, with_payload=True).points
            ib, in_ = [pt.id for pt in rb], [pt.id for pt in rn]
            filas.append({"pregunta": p["pregunta"], "relevantes": p["relevantes"],
                          "bge": [{"id": pt.id, "score": _r(pt.score), "seccion": pt.payload["seccion"], "fuente": pt.payload["fuente"]} for pt in rb],
                          "nomic": [{"id": pt.id, "score": _r(pt.score), "seccion": pt.payload["seccion"], "fuente": pt.payload["fuente"]} for pt in rn],
                          "interseccion": sorted(set(ib) & set(in_))})
        info = qc.get_collection(COLECCION_NAMED)
    return {"coleccion": COLECCION_NAMED, "pasos": pasos, "error_insertar_768_en_bge": error_insertar, "filas": filas,
            "puntos": info.points_count, "faltan": faltan}


# ----------------------------------------------------------------------------------------------
# 18 · Generadores: gemma3:4b vs llama3.1:8b (con y sin RAG) y latencia por etapa
# ----------------------------------------------------------------------------------------------
PREGUNTAS_DUELO = ["e01", "e04", "e05", "e13", "e17", "e20"]
try:  # el mismo sistema "sin contexto" que usa /api/rag
    from laboratorio.api.nucleo import SISTEMA_SIN_RAG
except Exception:  # noqa: BLE001
    SISTEMA_SIN_RAG = "Eres el asistente interno de Nébula Café. Responde en español, en pocas frases."
_cache_duelo: dict = {}


def _preguntas_duelo() -> list[dict]:
    ev = json.loads(config.ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
    por_id = {p["id"]: p for p in ev}
    return [por_id[i] for i in PREGUNTAS_DUELO if i in por_id]


def _recuperar_bge(pregunta: str, k: int) -> tuple[list[dict], float, float]:
    c = corpus()
    t0 = time.perf_counter()
    q = emb_sin_cache("bge-m3", pregunta)
    ms_embed = _ms(t0)
    t0 = time.perf_counter()
    D = emb("bge-m3", c["textos"])
    s = D @ q
    orden = np.argsort(-s)[:k]
    ms_busqueda = _ms(t0)
    return [{**c["trozos"][i], "score": float(s[i]), "i": int(i)} for i in orden], ms_embed, ms_busqueda


def emb_sin_cache(modelo: str, texto: str) -> np.ndarray:
    return np.asarray(_embed_crudo(modelo, [texto]).embeddings[0], dtype=np.float32)


def _chat_medido(modelo: str, mensajes: list[dict], num_predict: int = 220, keep_alive=None) -> dict:
    t0 = time.perf_counter()
    primero = None
    texto = []
    final = None
    try:
        kw = {"keep_alive": keep_alive} if keep_alive is not None else {}
        for parte in cliente_ollama().chat(model=modelo, messages=mensajes, stream=True,
                                           options={"temperature": 0, "num_predict": num_predict, "seed": 0}, **kw):
            if parte.message.content and primero is None:
                primero = _ms(t0)
            texto.append(parte.message.content or "")
            if getattr(parte, "done", False):
                final = parte
    except Exception as exc:  # noqa: BLE001
        raise _error_modelo(modelo, exc) from exc
    total = _ms(t0)
    ev_n = getattr(final, "eval_count", None) or 0
    ev_d = (getattr(final, "eval_duration", None) or 0) / 1e9
    return {"respuesta": "".join(texto), "ms_total": total, "ms_primer_token": primero,
            "tokens_generados": ev_n, "tokens_por_s": _r(ev_n / ev_d, 1) if ev_d else None,
            "tokens_prompt": getattr(final, "prompt_eval_count", None),
            "ms_prompt": _r((getattr(final, "prompt_eval_duration", 0) or 0) / 1e6, 1),
            "ms_generacion": _r((getattr(final, "eval_duration", 0) or 0) / 1e6, 1),
            "ms_carga": _r((getattr(final, "load_duration", 0) or 0) / 1e6, 1)}


def _verificar(texto: str, pregunta: dict, trozos: list[dict] | None) -> dict:
    """La misma comprobación que el paso 5 de la estación RAG (búsqueda literal de los datos en los documentos)."""
    from laboratorio.api.trocear_rag import _buscar_en_docs, _contiene, _extraer_datos, _norm as _norm_rag, _texto_busqueda

    docs = corpus()["docs"]
    normalizados = [_texto_busqueda(d["texto"]) for d in docs]
    datos = _extraer_datos(texto)
    for d in datos:
        h_ = _buscar_en_docs(d["texto"], docs, normalizados)
        d["en_documentos"] = h_ is not None
    citas = [int(n) for grupo in re.findall(r"\[(\d+(?:\s*[,;y]\s*\d+)*)\]", texto) for n in re.findall(r"\d+", grupo)]
    k = len(trozos or [])
    validas = [n for n in citas if 1 <= n <= k]
    citan_correcto = None
    if trozos and pregunta.get("debe_contener"):
        citan_correcto = any(pregunta["debe_contener"] in trozos[n - 1]["texto"] for n in validas)
    no_lo_se = "no lo encuentro" in _norm_rag(texto)
    fuera = bool(pregunta.get("fuera_de_dominio"))
    return {"datos": datos, "n_inventos": sum(1 for d in datos if not d["en_documentos"]),
            "n_verdaderos": sum(1 for d in datos if d["en_documentos"]),
            "citas": citas, "citas_validas": len(validas), "citas_invalidas": len(citas) - len(validas),
            "cita_trozo_correcto": citan_correcto, "dice_no_lo_se": no_lo_se,
            "no_lo_se_correcto": (no_lo_se == fuera),
            "dato_clave": _contiene(texto, pregunta.get("debe_contener")) if not fuera else None}


class PeticionDuelo(BaseModel):
    modelos: list[str] = Field(default_factory=lambda: [m["id"] for m in LLMS])
    modos: list[Literal["sin_rag", "con_rag"]] = Field(default_factory=lambda: ["sin_rag", "con_rag"])
    k: int = Field(4, ge=1, le=12)
    recalcular: bool = False


@router.post("/llm_duelo")
def llm_duelo(p: PeticionDuelo):
    from comun.rag import construir_mensajes

    def gen():
        preguntas = _preguntas_duelo()
        ok, faltan = _disponibles([m for m in p.modelos if m in {x["id"] for x in LLMS}])
        for f in faltan:
            yield {"paso": "falta", **f}
        if not _instalado("bge-m3"):
            raise ErrorLab("Para el modo con RAG necesito bge-m3.", "ollama pull bge-m3", "ollama")
        yield {"paso": "inicio", "preguntas": [{"id": q["id"], "pregunta": q["pregunta"], "debe_contener": q.get("debe_contener"),
                                                 "fuera_de_dominio": bool(q.get("fuera_de_dominio"))} for q in preguntas],
               "total": len(ok) * len(p.modos) * len(preguntas)}
        for m in ok:
            for modo in p.modos:
                for q in preguntas:
                    clave = (m, modo, q["id"], p.k)
                    if clave in _cache_duelo and not p.recalcular:
                        yield {**_cache_duelo[clave], "cache": True}
                        continue
                    trozos = None
                    if modo == "con_rag":
                        trozos, _, _ = _recuperar_bge(q["pregunta"], p.k)
                        mensajes = construir_mensajes(q["pregunta"], trozos)
                    else:
                        mensajes = [{"role": "system", "content": SISTEMA_SIN_RAG}, {"role": "user", "content": q["pregunta"]}]
                    r = _chat_medido(m, mensajes)
                    ev = {"paso": "respuesta", "modelo": m, "modo": modo, "id": q["id"], **r,
                          "verificacion": _verificar(r["respuesta"], q, trozos),
                          "trozos": [{"fuente": t["fuente"], "seccion": t["seccion"], "score": _r(t["score"])} for t in trozos or []]}
                    _cache_duelo[clave] = ev
                    yield ev
            ps = _ps().get(m) or {}
            yield {"paso": "memoria", "modelo": m, "memoria_bytes": ps.get("size"), "vram_bytes": ps.get("size_vram"),
                   "contexto": ps.get("context_length")}
        yield {"paso": "fin"}

    return _sse(gen())


class PeticionEtapas(BaseModel):
    combos: list[list[str]] = Field(default_factory=lambda: [["bge-m3", "gemma3:4b"], ["nomic-embed-text", "gemma3:4b"], ["bge-m3", "llama3.1:8b"]])
    ks: list[int] = Field(default_factory=lambda: [3, 12])
    repeticiones: int = Field(3, ge=1, le=10)
    recarga: bool = False
    pregunta: str = Field("¿Puedo entrar con mi perro al local de Barrio Italia?", max_length=300)


@router.post("/latencia_etapas")
def latencia_etapas(p: PeticionEtapas):
    from comun.rag import construir_mensajes

    def gen():
        c = corpus()
        yield {"paso": "inicio", "total": len(p.combos) * len(p.ks)}
        for emb_m, llm in p.combos:
            if emb_m not in IDS_EMB or not _instalado(emb_m) or not _instalado(llm):
                yield {"paso": "falta", "modelo": f"{emb_m} + {llm}", "como_arreglar": f"ollama pull {emb_m} / ollama pull {llm}"}
                continue
            var = VARIANTES[OFICIAL[emb_m]]
            D = emb(emb_m, [var["pd"] + t for t in c["textos"]])
            for k in p.ks:
                ms_e, ms_b = [], []
                orden = None
                for _ in range(p.repeticiones):
                    t0 = time.perf_counter()
                    q = emb_sin_cache(emb_m, var["pq"] + p.pregunta)
                    ms_e.append(_ms(t0))
                    t0 = time.perf_counter()
                    s = D @ q
                    orden = np.argsort(-s)[:k]
                    ms_b.append(_ms(t0))
                trozos = [c["trozos"][i] for i in orden]
                mensajes = construir_mensajes(p.pregunta, trozos)
                if p.recarga:
                    try:
                        _http("/api/generate", {"model": llm, "keep_alive": 0}, timeout=60)
                        time.sleep(1.0)
                    except ErrorLab:
                        pass
                r = _chat_medido(llm, mensajes, num_predict=80)
                ps = _ps().get(llm) or {}
                pct = lambda xs, q_: _r(float(np.percentile(xs, q_)), 2)  # noqa: E731
                yield {"paso": "resultado", "embedder": emb_m, "llm": llm, "k": k,
                       "embed_p50": pct(ms_e, 50), "embed_p95": pct(ms_e, 95), "busqueda_p50": pct(ms_b, 50), "busqueda_p95": pct(ms_b, 95),
                       "carga": r["ms_carga"], "prompt": r["ms_prompt"], "generacion": r["ms_generacion"],
                       "primer_token": r["ms_primer_token"], "total_llm": r["ms_total"], "tokens_prompt": r["tokens_prompt"],
                       "tokens_generados": r["tokens_generados"], "tokens_por_s": r["tokens_por_s"],
                       "vram_llm": ps.get("size_vram"), "recarga": p.recarga, "respuesta": r["respuesta"][:300]}
        yield {"paso": "fin"}

    return _sse(gen())


# ---- fin del archivo ----
