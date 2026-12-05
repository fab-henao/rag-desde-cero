"""Corrector automático de ejercicios de código.

Cada ejercicio tiene:
  - un archivo para el alumno (con funciones a completar que lanzan NotImplementedError),
  - un archivo de pruebas con funciones `test_*(m)` que reciben el módulo del alumno,
  - una solución de referencia (se usa con --solucion para validar las pruebas).

En el archivo de pruebas se puede declarar REQUIERE = ["ollama"] o ["ollama", "qdrant"].
"""
import importlib.util
import sys
import time
import traceback
import urllib.request
from pathlib import Path

from comun.config import MODELO_EMBEDDINGS, MODELO_LLM, OLLAMA_URL, QDRANT_URL


def cargar_modulo(ruta: Path, nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def servicio_disponible(nombre: str) -> bool:
    url = {"ollama": f"{OLLAMA_URL}/api/version", "qdrant": f"{QDRANT_URL}/readyz"}.get(nombre)
    if not url:
        return True
    try:
        with urllib.request.urlopen(url, timeout=3):
            return True
    except Exception:
        return False


def modelos_faltantes() -> list[str]:
    """Modelos configurados (.env) que no están descargados en Ollama."""
    import json

    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as r:
            nombres = {m["name"] for m in json.load(r).get("models", [])}
    except Exception:
        return []
    instalados = nombres | {n.removesuffix(":latest") for n in nombres}
    return [m for m in (MODELO_EMBEDDINGS, MODELO_LLM) if m not in instalados and f"{m}:latest" not in instalados]


def ejecutar(nivel: dict, ej: dict, solucion: bool = False) -> dict:
    """Ejecuta las pruebas. Devuelve {"aprobado", "resultados": [(nombre, ok, mensaje)], "faltan": [...]}."""
    base: Path = nivel["_dir"]
    ruta_alumno = base / (ej["solucion"] if solucion else ej["archivo"])
    pruebas = cargar_modulo(base / ej["prueba"], f"pruebas_{ej['id'].replace('.', '_')}")
    requiere = getattr(pruebas, "REQUIERE", [])
    faltan = [s for s in requiere if not servicio_disponible(s)]
    if "ollama" in requiere and "ollama" not in faltan:
        faltan += [f"el modelo {m} (ejecuta: ollama pull {m})" for m in modelos_faltantes()]
    if faltan:
        return {"aprobado": False, "resultados": [], "faltan": faltan}

    resultados = []
    try:
        alumno = cargar_modulo(ruta_alumno, f"alumno_{ej['id'].replace('.', '_')}")
    except Exception as e:  # error de sintaxis o de import en el archivo del alumno
        detalle = "".join(traceback.format_exception_only(type(e), e)).strip()
        return {"aprobado": False, "resultados": [("cargar el archivo", False, detalle)], "faltan": []}

    for nombre in sorted(n for n in dir(pruebas) if n.startswith("test_")):
        funcion = getattr(pruebas, nombre)
        inicio = time.perf_counter()
        try:
            funcion(alumno)
            resultados.append((nombre, True, f"{time.perf_counter() - inicio:.1f}s"))
        except NotImplementedError as e:
            detalle = str(e).strip()
            resultados.append((nombre, False, f"Todavía no implementado: {detalle}" if detalle else "Todavía no implementado."))
        except AssertionError as e:
            resultados.append((nombre, False, str(e) or "La comprobación falló."))
        except Exception as e:
            ultimo = traceback.extract_tb(e.__traceback__)[-1]
            resultados.append(
                (nombre, False, f"{type(e).__name__}: {e} (en {Path(ultimo.filename).name}:{ultimo.lineno})")
            )
    aprobado = bool(resultados) and all(ok for _, ok, _ in resultados)
    return {"aprobado": aprobado, "resultados": resultados, "faltan": []}
