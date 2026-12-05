"""Utilidades compartidas por todos los endpoints del laboratorio.

Los agentes que crean estaciones pueden importar de aquí en sus routers:

    from laboratorio.compartido import (
        COLECCION_LAB, ErrorLab, con_ollama, con_qdrant, embed_uno, embed_varios,
        puntos_coleccion, base_pca, proyectar_vector, preparar_coleccion, tokenizar_bge,
    )

Reglas:
- El laboratorio SOLO usa colecciones de Qdrant con prefijo "lab_" (usa nombre_coleccion_lab()).
- Si falla Ollama o Qdrant, lanza ErrorLab (se convierte en HTTP 503 con un mensaje en español
  y la instrucción para arreglarlo). Usa los context managers con_ollama() / con_qdrant().
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import ollama

from comun import config
from comun import llm as _llm
from comun.llm import embed as _embed
from comun.texto import cargar_documentos, trocear_documentos

COLECCION_LAB = "lab_nebula"
DIR_MODELOS = config.DIR_DATOS / "modelos"
ARCHIVO_TOKENIZER = DIR_MODELOS / "tokenizer_bge_m3.json"
URL_TOKENIZER = "https://huggingface.co/BAAI/bge-m3/resolve/main/tokenizer.json"
ARCHIVO_GLOSARIO = config.DIR_DATOS / "glosario.json"


def url_rapida(url: str) -> str:
    """En Windows 'localhost' prueba primero IPv6 (::1) y tarda ~2 s en fallar si el servicio solo escucha
    en IPv4 (le pasa a Ollama). Dentro del laboratorio usamos 127.0.0.1 para que los tiempos medidos sean reales."""
    return url.replace("://localhost", "://127.0.0.1")


# El laboratorio reutiliza comun.llm.embed/chat, pero con un cliente que apunta a 127.0.0.1 (ver url_rapida).
_llm.cliente_ollama = ollama.Client(host=url_rapida(config.OLLAMA_URL))


def cliente_ollama() -> ollama.Client:
    """Cliente de Ollama compartido (el mismo que usa comun.llm.embed/chat dentro del laboratorio)."""
    return _llm.cliente_ollama


def calentar_modelos() -> None:
    """Carga bge-m3 en memoria en segundo plano para que la primera medición no incluya la carga del modelo."""
    def _calentar():
        try:
            _embed("hola")
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=_calentar, daemon=True).start()


# ----------------------------------------------------------------------------------------------
# Errores con instrucciones
# ----------------------------------------------------------------------------------------------
class ErrorLab(Exception):
    """Error pensado para el alumno: qué pasó + cómo arreglarlo.

    servidor.py lo convierte en JSON: {"error", "como_arreglar", "servicio"} con el código HTTP dado.
    """

    def __init__(self, mensaje: str, como_arreglar: str = "", servicio: str = "", estado_http: int = 503):
        super().__init__(mensaje)
        self.mensaje = mensaje
        self.como_arreglar = como_arreglar
        self.servicio = servicio
        self.estado_http = estado_http

    def a_dict(self) -> dict:
        return {"error": self.mensaje, "como_arreglar": self.como_arreglar, "servicio": self.servicio}


ARREGLO_OLLAMA = (
    "Abre Ollama (menú Inicio → Ollama) o ejecuta 'ollama serve' en una terminal. "
    "También puedes hacer doble clic en INICIAR.bat, que lo abre por ti."
)
ARREGLO_QDRANT = (
    "Abre Docker Desktop y ejecuta 'docker compose up -d qdrant' en la carpeta del curso "
    "(o haz doble clic en INICIAR.bat)."
)


def nombre_coleccion_lab(sufijo: str = "nebula") -> str:
    """Devuelve un nombre de colección válido para el laboratorio (siempre con prefijo lab_)."""
    sufijo = sufijo.removeprefix("lab_")
    return f"lab_{sufijo}"


def _es_conexion(exc: BaseException) -> bool:
    texto = f"{type(exc).__name__} {exc}".lower()
    claves = ("connect", "connection", "refused", "timed out", "timeout", "10061", "unreachable", "failed to establish")
    return any(c in texto for c in claves)


@contextmanager
def con_ollama():
    """Envuelve llamadas a Ollama y traduce sus errores a ErrorLab con instrucciones."""
    try:
        yield
    except ErrorLab:
        raise
    except Exception as exc:  # noqa: BLE001
        texto = str(exc)
        if "not found" in texto.lower() and "model" in texto.lower():
            modelo = config.MODELO_EMBEDDINGS if config.MODELO_EMBEDDINGS in texto else config.MODELO_LLM
            raise ErrorLab(
                f"Ollama está encendido pero falta el modelo '{modelo}'.",
                f"Descárgalo con: ollama pull {modelo}",
                "ollama",
            ) from exc
        if _es_conexion(exc):
            raise ErrorLab(
                f"No puedo hablar con Ollama en {config.OLLAMA_URL}. ¿Está abierto?", ARREGLO_OLLAMA, "ollama"
            ) from exc
        raise ErrorLab(f"Ollama devolvió un error: {texto}", "Revisa la ventana de Ollama o reinícialo.", "ollama") from exc


@contextmanager
def con_qdrant():
    """Envuelve llamadas a Qdrant y traduce sus errores a ErrorLab con instrucciones."""
    try:
        yield
    except ErrorLab:
        raise
    except Exception as exc:  # noqa: BLE001
        if _es_conexion(exc):
            raise ErrorLab(
                f"No puedo hablar con Qdrant en {config.QDRANT_URL}. ¿Está encendido Docker?", ARREGLO_QDRANT, "qdrant"
            ) from exc
        texto = str(exc)
        if "not found" in texto.lower() or "doesn't exist" in texto.lower():
            raise ErrorLab(
                "La colección del laboratorio todavía no existe.",
                "Ve al Panel de control y pulsa 'Preparar datos de práctica'.",
                "qdrant",
                estado_http=409,
            ) from exc
        raise ErrorLab(f"Qdrant devolvió un error: {texto}", ARREGLO_QDRANT, "qdrant") from exc


# ----------------------------------------------------------------------------------------------
# Embeddings
# ----------------------------------------------------------------------------------------------
def embed_varios(textos: list[str]) -> np.ndarray:
    """Matriz (n, 1024) con los embeddings de bge-m3. Lanza ErrorLab si Ollama falla."""
    with con_ollama():
        return _embed(list(textos))


def embed_uno(texto: str) -> np.ndarray:
    """Vector (1024,) de un texto."""
    return embed_varios([texto])[0]


def estadisticas_vector(v: np.ndarray) -> dict:
    v = np.asarray(v, dtype=np.float64)
    return {
        "dimensiones": int(v.shape[0]),
        "norma": round(float(np.linalg.norm(v)), 6),
        "min": round(float(v.min()), 6),
        "max": round(float(v.max()), 6),
        "media": round(float(v.mean()), 6),
    }


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ----------------------------------------------------------------------------------------------
# Tokenizer real de bge-m3 (XLM-RoBERTa)
# ----------------------------------------------------------------------------------------------
_tok: dict = {"tokenizer": None, "estado": "sin_iniciar", "aviso": None, "bytes": 0, "total": 0, "fallo_en": 0.0}
_tokenizer_lock = threading.Lock()


def _descargar_tokenizer() -> None:
    """Descarga tokenizer.json de bge-m3 (unos 17 MB) en segundo plano, una sola vez."""
    try:
        DIR_MODELOS.mkdir(parents=True, exist_ok=True)
        temporal = ARCHIVO_TOKENIZER.with_suffix(".descargando")
        peticion = urllib.request.Request(URL_TOKENIZER, headers={"User-Agent": "laboratorio-rag"})
        with urllib.request.urlopen(peticion, timeout=30) as r, open(temporal, "wb") as f:
            _tok["total"] = int(r.headers.get("Content-Length") or 0)
            while True:
                bloque = r.read(256 * 1024)
                if not bloque:
                    break
                f.write(bloque)
                _tok["bytes"] += len(bloque)
        temporal.replace(ARCHIVO_TOKENIZER)
        _cargar_desde_archivo()
    except Exception as exc:  # noqa: BLE001
        _tok.update(estado="fallo", fallo_en=time.time(), aviso=(
            f"No pude descargar el tokenizador real de bge-m3 ({type(exc).__name__}). Uso un respaldo que separa "
            "por palabras: los tokens reales son más pequeños (trozos de palabra). Se reintentará en un minuto; "
            f"también puedes copiar tokenizer.json a {ARCHIVO_TOKENIZER}."))


def _cargar_desde_archivo() -> None:
    from tokenizers import Tokenizer

    try:
        _tok.update(tokenizer=Tokenizer.from_file(str(ARCHIVO_TOKENIZER)), estado="listo", aviso=None)
    except Exception as exc:  # noqa: BLE001
        ARCHIVO_TOKENIZER.unlink(missing_ok=True)  # archivo corrupto: se volverá a descargar
        _tok.update(estado="fallo", fallo_en=time.time(), aviso=f"El archivo del tokenizador estaba dañado ({exc}).")


def precargar_tokenizer() -> None:
    """Carga el tokenizador si ya está en disco o empieza a descargarlo en segundo plano. No bloquea."""
    with _tokenizer_lock:
        if _tok["estado"] in ("listo", "descargando"):
            return
        if _tok["estado"] == "fallo" and time.time() - _tok["fallo_en"] < 60:
            return
        if ARCHIVO_TOKENIZER.exists():
            _cargar_desde_archivo()
            return
        _tok.update(estado="descargando", bytes=0, total=0)
        threading.Thread(target=_descargar_tokenizer, daemon=True).start()


def _cargar_tokenizer():
    precargar_tokenizer()
    if _tok["estado"] == "descargando":
        mb = _tok["bytes"] / 1e6
        total = f" de {_tok['total'] / 1e6:.0f}" if _tok["total"] else ""
        _tok["aviso"] = (f"Descargando el tokenizador real de bge-m3 ({mb:.1f}{total} MB, solo la primera vez). "
                         "Mientras tanto uso un respaldo que separa por palabras; vuelve a probar en unos segundos.")
    return _tok["tokenizer"]


def estado_tokenizer() -> dict:
    return {k: v for k, v in _tok.items() if k != "tokenizer"}


def tokenizar_bge(texto: str) -> tuple[list[dict], str | None]:
    """Tokens reales de bge-m3: [{texto, id, inicio, fin, especial}] y un aviso si se usó el respaldo."""
    import re

    tk = _cargar_tokenizer()
    if tk is None:
        tokens = [
            {"texto": m.group(0), "id": None, "inicio": m.start(), "fin": m.end(), "especial": False}
            for m in re.finditer(r"\w+|[^\w\s]", texto)
        ]
        return tokens, _tok["aviso"]
    enc = tk.encode(texto)
    tokens = []
    for t, ident, (ini, fin), esp in zip(enc.tokens, enc.ids, enc.offsets, enc.special_tokens_mask):
        tokens.append({"texto": t, "id": int(ident), "inicio": int(ini), "fin": int(fin), "especial": bool(esp)})
    return tokens, None


def contar_tokens(texto: str) -> int:
    tokens, _ = tokenizar_bge(texto)
    return len(tokens)


# ----------------------------------------------------------------------------------------------
# Colección del laboratorio y PCA
# ----------------------------------------------------------------------------------------------
_cache_puntos: dict[str, dict] = {}
_lock_puntos = threading.Lock()


_qdrant = None


def cliente():
    """Cliente de Qdrant compartido (reutiliza la conexión entre peticiones)."""
    global _qdrant
    if _qdrant is None:
        from qdrant_client import QdrantClient

        _qdrant = QdrantClient(url=url_rapida(config.QDRANT_URL), timeout=30)
    return _qdrant


def trozos_documentos() -> list[dict]:
    """Los trozos de datos/documentos tal como los indexa el laboratorio (tamaño 600, solape 100)."""
    return trocear_documentos(cargar_documentos(config.DIR_DOCUMENTOS))


def preparar_coleccion(forzar: bool = False, coleccion: str = COLECCION_LAB) -> dict:
    """Asegura la colección del laboratorio con todos los trozos. Idempotente."""
    from comun.base_vectorial import indexar

    if not coleccion.startswith("lab_"):
        raise ErrorLab("El laboratorio solo puede usar colecciones con prefijo lab_.", "", "qdrant", 400)
    inicio = time.perf_counter()
    trozos = trozos_documentos()
    with con_qdrant():
        qc = cliente()
        existe = qc.collection_exists(coleccion)
        n_actual = qc.count(coleccion, exact=True).count if existe else 0
    if existe and n_actual == len(trozos) and not forzar:
        return {
            "coleccion": coleccion,
            "trozos": len(trozos),
            "creada": False,
            "ms": round((time.perf_counter() - inicio) * 1000, 1),
            "mensaje": "La colección ya estaba lista.",
        }
    with con_qdrant(), con_ollama():
        indexar(trozos, coleccion=coleccion, recrear=True)
    _cache_puntos.pop(coleccion, None)
    return {
        "coleccion": coleccion,
        "trozos": len(trozos),
        "creada": True,
        "ms": round((time.perf_counter() - inicio) * 1000, 1),
        "mensaje": f"Indexé {len(trozos)} trozos en '{coleccion}'.",
    }


def puntos_coleccion(coleccion: str = COLECCION_LAB) -> dict:
    """Todos los puntos con vectores y base PCA (cacheado; se refresca si cambia el nº de puntos).

    Devuelve {"puntos": [{id, clave, fuente, seccion, texto}], "matriz": np.ndarray (n, d),
              "fuentes": [..], "pca": {"media", "componentes" (2, d), "varianza": [v1, v2]},
              "xy": np.ndarray (n, 2)}
    """
    with con_qdrant():
        qc = cliente()
        if not qc.collection_exists(coleccion):
            raise ErrorLab(
                f"La colección '{coleccion}' todavía no existe.",
                "Ve al Panel de control (#inicio) y pulsa 'Preparar datos de práctica'.",
                "qdrant",
                estado_http=409,
            )
        n = qc.count(coleccion, exact=True).count
    with _lock_puntos:
        cache = _cache_puntos.get(coleccion)
        if cache and cache["n"] == n:
            return cache
        registros = []
        offset = None
        with con_qdrant():
            while True:
                lote, offset = qc.scroll(coleccion, limit=256, offset=offset, with_payload=True, with_vectors=True)
                registros.extend(lote)
                if offset is None:
                    break
        registros.sort(key=lambda p: (p.payload.get("fuente", ""), p.payload.get("id", "")))
        puntos = [
            {
                "id": str(p.id),
                "clave": p.payload.get("id", ""),
                "fuente": p.payload.get("fuente", ""),
                "seccion": p.payload.get("seccion", ""),
                "texto": p.payload.get("texto", ""),
            }
            for p in registros
        ]
        matriz = np.array([p.vector for p in registros], dtype=np.float64) if registros else np.zeros((0, 1024))
        fuentes = sorted({p["fuente"] for p in puntos})
        pca = _calcular_pca(matriz)
        xy = _proyectar(matriz, pca) if len(puntos) else np.zeros((0, 2))
        cache = {"n": n, "puntos": puntos, "matriz": matriz, "fuentes": fuentes, "pca": pca, "xy": xy}
        _cache_puntos[coleccion] = cache
        return cache


def _calcular_pca(matriz: np.ndarray) -> dict:
    if len(matriz) < 2:
        d = matriz.shape[1] if matriz.ndim == 2 else 1024
        return {"media": np.zeros(d), "componentes": np.eye(2, d), "varianza": [0.0, 0.0]}
    media = matriz.mean(axis=0)
    centrada = matriz - media
    _, s, vt = np.linalg.svd(centrada, full_matrices=False)
    var = (s**2) / np.sum(s**2)
    componentes = vt[:2].copy()
    # Signo estable: que la coordenada máxima en valor absoluto de cada eje sea positiva.
    for i in range(2):
        if componentes[i][np.argmax(np.abs(componentes[i]))] < 0:
            componentes[i] *= -1
    return {"media": media, "componentes": componentes, "varianza": [float(var[0]), float(var[1])]}


def _proyectar(m: np.ndarray, pca: dict) -> np.ndarray:
    return (np.atleast_2d(m) - pca["media"]) @ pca["componentes"].T


def base_pca(coleccion: str = COLECCION_LAB) -> dict:
    return puntos_coleccion(coleccion)["pca"]


def proyectar_vector(v: np.ndarray, coleccion: str = COLECCION_LAB) -> list[float]:
    """Coordenadas 2D [x, y] de un vector en la MISMA base PCA que el mapa de la colección."""
    xy = _proyectar(np.asarray(v, dtype=np.float64), base_pca(coleccion))[0]
    return [round(float(xy[0]), 6), round(float(xy[1]), 6)]


# ----------------------------------------------------------------------------------------------
# Glosario
# ----------------------------------------------------------------------------------------------
def leer_glosario() -> dict:
    if not ARCHIVO_GLOSARIO.exists():
        return {"terminos": []}
    try:
        datos = json.loads(Path(ARCHIVO_GLOSARIO).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"terminos": [], "aviso": f"datos/glosario.json no se pudo leer: {exc}"}
    if isinstance(datos, list):
        datos = {"terminos": datos}
    datos.setdefault("terminos", [])
    return datos
