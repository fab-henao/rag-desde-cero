"""Guarda tu progreso en progreso.json (en la raíz del proyecto)."""
import json
from datetime import datetime

from comun.config import RAIZ

ARCHIVO = RAIZ / "progreso.json"


def ahora() -> str:
    return datetime.now().isoformat(timespec="seconds")


def cargar() -> dict:
    if ARCHIVO.exists():
        return json.loads(ARCHIVO.read_text(encoding="utf-8"))
    return {"inicio": ahora(), "diagnostico": [], "niveles": {}, "repaso": {}}


def guardar(p: dict) -> None:
    ARCHIVO.write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")


def nivel(p: dict, n: int) -> dict:
    datos = p["niveles"].setdefault(str(n), {})
    datos.setdefault("quiz", [])
    datos.setdefault("examen", [])
    datos.setdefault("ejercicios", {})
    datos.setdefault("pistas", {})
    datos.setdefault("caso", None)
    return datos


def registrar_fallo(p: dict, id_pregunta: str) -> None:
    r = p["repaso"].setdefault(id_pregunta, {"fallos": 0, "aciertos_seguidos": 0})
    r["fallos"] += 1
    r["aciertos_seguidos"] = 0


def registrar_acierto_repaso(p: dict, id_pregunta: str) -> bool:
    """Devuelve True si la pregunta sale de la cola de repaso (2 aciertos seguidos)."""
    r = p["repaso"].get(id_pregunta)
    if not r:
        return False
    r["aciertos_seguidos"] += 1
    if r["aciertos_seguidos"] >= 2:
        del p["repaso"][id_pregunta]
        return True
    return False
