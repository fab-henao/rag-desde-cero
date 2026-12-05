"""Registro de consultas en JSONL (lección 11) que usa el paso 3 de Streamlit (lección 6).

Cada línea del archivo es un JSON independiente ("JSON Lines"): se agrega al final sin reescribir nada,
así que es seguro y rápido. Hay dos tipos de línea:

    {"tipo": "consulta", "id": "...", "pregunta": ..., "autonoma": ..., "ids": [...], "scores": [...],
     "latencias": {"reformular": s, "buscar": s, "generar": s, "total": s}, "modelo_llm": ..., "modelo_emb": ...}
    {"tipo": "feedback", "id": "...", "valor": 1 | 0}          # 1 = 👍, 0 = 👎 (lo que devuelve st.feedback)
"""
import json
import time
import uuid
from pathlib import Path

import numpy as np

from comun.config import DIR_SALIDAS

ARCHIVO_REGISTRO = DIR_SALIDAS / "n6_registro.jsonl"


def registrar(datos: dict, archivo: Path = ARCHIVO_REGISTRO) -> str:
    """Agrega una consulta al registro y devuelve su id (para asociarle el feedback después)."""
    archivo.parent.mkdir(exist_ok=True)
    fila = {"tipo": "consulta", "id": uuid.uuid4().hex[:12], "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **datos}
    with archivo.open("a", encoding="utf-8") as f:
        f.write(json.dumps(fila, ensure_ascii=False) + "\n")
    return fila["id"]


def guardar_feedback(id_consulta: str, valor: int | None, archivo: Path = ARCHIVO_REGISTRO) -> None:
    """Guarda un 👍 (1) o 👎 (0). Si la persona lo cambia, gana la última línea."""
    if valor is None:
        return
    with archivo.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"tipo": "feedback", "id": id_consulta, "valor": int(valor)}) + "\n")


def leer_registro(archivo: Path = ARCHIVO_REGISTRO) -> list[dict]:
    """Devuelve las consultas con su feedback (None si nadie votó)."""
    if not archivo.exists():
        return []
    consultas, feedback = {}, {}
    for linea in archivo.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        fila = json.loads(linea)
        if fila.get("tipo") == "feedback":
            feedback[fila["id"]] = fila["valor"]
        else:
            consultas[fila["id"]] = fila
    return [{**c, "feedback": feedback.get(i)} for i, c in consultas.items()]


def percentiles(valores: list[float]) -> dict:
    """p50 (lo típico) y p95 (lo que sufre 1 de cada 20 personas)."""
    if not valores:
        return {"p50": 0.0, "p95": 0.0, "n": 0}
    return {"p50": float(np.percentile(valores, 50)), "p95": float(np.percentile(valores, 95)), "n": len(valores)}
