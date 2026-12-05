"""Descubre los niveles del curso (carpetas niveles/*/nivel.json) y calcula notas."""
import json
from pathlib import Path

from comun.config import DIR_NIVELES

PESOS = {"quiz": 0.15, "ejercicios": 0.35, "caso": 0.20, "examen": 0.30}

# Para desbloquear el siguiente nivel hay que sacar al menos esto en el examen.
# Es exigente a propósito: el siguiente nivel se apoya en este.
UMBRAL_APROBADO = 0.90


def listar() -> list[dict]:
    niveles = []
    for manifiesto in sorted(DIR_NIVELES.glob("*/nivel.json")):
        datos = json.loads(manifiesto.read_text(encoding="utf-8"))
        datos["_dir"] = manifiesto.parent
        niveles.append(datos)
    return sorted(niveles, key=lambda d: d["nivel"])


def obtener(n: int) -> dict:
    for d in listar():
        if d["nivel"] == n:
            return d
    raise SystemExit(f"No existe el nivel {n}. Usa `uv run curso estado` para ver los niveles.")


def preguntas(nivel: dict) -> list[dict]:
    ruta: Path = nivel["_dir"] / "preguntas.json"
    if not ruta.exists():
        return []
    lista = json.loads(ruta.read_text(encoding="utf-8"))["preguntas"]
    for q in lista:
        q["_nivel"] = nivel["nivel"]
    return lista


def todas_las_preguntas() -> dict[str, dict]:
    return {q["id"]: q for nv in listar() for q in preguntas(nv)}


def buscar_ejercicio(id_ejercicio: str) -> tuple[dict, dict]:
    for nv in listar():
        for ej in nv.get("ejercicios", []):
            if ej["id"] == id_ejercicio:
                return nv, ej
    raise SystemExit(f"No existe el ejercicio {id_ejercicio}. Usa `uv run curso ejercicios <nivel>`.")


def resumen(nivel: dict, datos: dict) -> dict:
    """Calcula los componentes de la nota (0-1) y si el nivel está completo."""
    quiz = max((r["puntaje"] for r in datos.get("quiz", [])), default=0.0)
    examen = max((r["puntaje"] for r in datos.get("examen", [])), default=0.0)
    aprobado_examen = any(r.get("aprobado") for r in datos.get("examen", []))
    ejercicios = nivel.get("ejercicios", [])
    hechos = [e for e in ejercicios if datos.get("ejercicios", {}).get(e["id"], {}).get("aprobado")]
    total_puntos = sum(e.get("puntos", 10) for e in ejercicios) or 1
    pct_ej = sum(e.get("puntos", 10) for e in hechos) / total_puntos if ejercicios else 1.0
    obligatorios_ok = all(
        datos.get("ejercicios", {}).get(e["id"], {}).get("aprobado")
        for e in ejercicios
        if e.get("obligatorio", True)
    )
    caso = datos.get("caso")
    pct_caso = (caso["puntaje"] / caso["max"]) if caso and caso.get("max") else 0.0
    tiene_caso = bool(nivel.get("caso"))
    nota = (
        PESOS["quiz"] * quiz
        + PESOS["ejercicios"] * pct_ej
        + PESOS["caso"] * (pct_caso if tiene_caso else 1.0)
        + PESOS["examen"] * examen
    )
    completo = aprobado_examen and obligatorios_ok and (caso is not None or not tiene_caso)
    return {
        "quiz": quiz,
        "examen": examen,
        "aprobado_examen": aprobado_examen,
        "ejercicios": pct_ej,
        "ejercicios_hechos": len(hechos),
        "ejercicios_total": len(ejercicios),
        "caso": pct_caso,
        "caso_hecho": caso is not None,
        "nota": nota,
        "completo": completo,
    }
