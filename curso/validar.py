"""Valida que un nivel esté bien construido (para quien escribe el curso).

    uv run curso validar            -> todos los niveles
    uv run curso validar 2          -> solo el nivel 2
    uv run curso validar 2 --lecciones  -> además ejecuta cada lección de principio a fin
"""
import json
import os
import py_compile
import subprocess
import sys
from pathlib import Path

from . import ejercicios as ej_mod
from . import niveles as nv_mod

TIPOS = {
    "opcion_multiple": ["opciones", "correcta"],
    "verdadero_falso": ["correcta"],
    "multiple_respuesta": ["opciones", "correctas"],
    "numerica": ["respuesta"],
    "ordenar": ["elementos"],
    "completar": ["respuestas_aceptadas"],
}
MINIMOS = {"quiz": 18, "examen": 14, "diagnostico": 3}


def validar_preguntas(nivel: dict, errores: list, avisos: list, ids_globales: set):
    ruta = nivel["_dir"] / "preguntas.json"
    if not ruta.exists():
        errores.append("Falta preguntas.json")
        return
    try:
        lista = json.loads(ruta.read_text(encoding="utf-8"))["preguntas"]
    except Exception as e:
        errores.append(f"preguntas.json no es JSON válido: {e}")
        return
    conteo = {"quiz": 0, "examen": 0, "diagnostico": 0}
    for q in lista:
        qid = q.get("id", "?")
        for campo in ["id", "tipo", "uso", "tema", "dificultad", "pregunta", "explicacion"]:
            if campo not in q:
                errores.append(f"{qid}: falta el campo '{campo}'")
        if qid in ids_globales:
            errores.append(f"{qid}: id repetido")
        ids_globales.add(qid)
        tipo = q.get("tipo")
        if tipo not in TIPOS:
            errores.append(f"{qid}: tipo desconocido '{tipo}'")
            continue
        for campo in TIPOS[tipo]:
            if campo not in q:
                errores.append(f"{qid}: el tipo {tipo} necesita '{campo}'")
        if tipo == "opcion_multiple" and "opciones" in q:
            if not (3 <= len(q["opciones"]) <= 6):
                errores.append(f"{qid}: debe tener entre 3 y 6 opciones")
            if not isinstance(q.get("correcta"), int) or not 0 <= q["correcta"] < len(q["opciones"]):
                errores.append(f"{qid}: 'correcta' fuera de rango")
            if len(set(q["opciones"])) != len(q["opciones"]):
                errores.append(f"{qid}: opciones repetidas")
        if tipo == "multiple_respuesta" and "opciones" in q:
            c = q.get("correctas", [])
            if not c or any(not isinstance(i, int) or not 0 <= i < len(q["opciones"]) for i in c):
                errores.append(f"{qid}: 'correctas' fuera de rango o vacía")
        if tipo == "verdadero_falso" and not isinstance(q.get("correcta"), bool):
            errores.append(f"{qid}: 'correcta' debe ser true/false")
        if tipo == "ordenar" and not (3 <= len(q.get("elementos", [])) <= 7):
            errores.append(f"{qid}: 'elementos' debe tener entre 3 y 7 elementos")
        if tipo == "numerica" and not isinstance(q.get("respuesta"), (int, float)):
            errores.append(f"{qid}: 'respuesta' debe ser un número")
        if not isinstance(q.get("dificultad"), int) or not 1 <= q.get("dificultad", 0) <= 3:
            errores.append(f"{qid}: 'dificultad' debe ser 1, 2 o 3")
        usos = q.get("uso", [])
        if not isinstance(usos, list) or not usos or any(u not in conteo for u in usos):
            errores.append(f"{qid}: 'uso' debe ser lista con 'quiz', 'examen' y/o 'diagnostico'")
            continue
        if "quiz" in usos and "examen" in usos:
            errores.append(f"{qid}: una pregunta no puede ser de quiz y de examen a la vez")
        for u in usos:
            conteo[u] += 1
    for uso, minimo in MINIMOS.items():
        if conteo[uso] < minimo:
            errores.append(f"Hay {conteo[uso]} preguntas de '{uso}' (mínimo {minimo})")
    if conteo["diagnostico"] != 3:
        errores.append(f"Debe haber exactamente 3 preguntas de diagnóstico (hay {conteo['diagnostico']})")
    tipos = {q.get("tipo") for q in lista}
    if len(tipos) < 4:
        avisos.append(f"Solo se usan {len(tipos)} tipos de pregunta (se recomiendan 4 o más)")
    temas = {q.get("tema") for q in lista if "examen" in q.get("uso", [])}
    if len(temas) < 3:
        avisos.append(f"El examen solo cubre {len(temas)} tema(s)")
    if nivel.get("examen", {}).get("num_preguntas", 0) > conteo["examen"]:
        errores.append("examen.num_preguntas es mayor que el banco de preguntas de examen")


def validar_nivel(nivel: dict, ejecutar_lecciones: bool, ids_globales: set) -> tuple[list, list]:
    errores, avisos = [], []
    base: Path = nivel["_dir"]
    for campo in ["nivel", "slug", "titulo", "descripcion", "objetivos", "horas_estimadas", "lecciones", "examen"]:
        if campo not in nivel:
            errores.append(f"nivel.json: falta '{campo}'")
    if not (base / "README.md").exists():
        errores.append("Falta README.md")

    for lec in nivel.get("lecciones", []):
        ruta = base / lec["archivo"]
        if not ruta.exists():
            errores.append(f"Falta la lección {lec['archivo']}")
            continue
        if ruta.suffix == ".py":
            try:
                py_compile.compile(str(ruta), doraise=True)
            except py_compile.PyCompileError as e:
                errores.append(f"{lec['archivo']}: error de sintaxis: {e.msg}")
                continue
            if ejecutar_lecciones:
                entorno = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8", "CURSO_NO_INTERACTIVO": "1"}
                try:
                    r = subprocess.run(
                        [sys.executable, str(ruta)], cwd=base, env=entorno,
                        capture_output=True, text=True, encoding="utf-8", timeout=900,
                    )
                    if r.returncode != 0:
                        errores.append(f"{lec['archivo']} falla al ejecutarse:\n{r.stderr[-1500:]}")
                except subprocess.TimeoutExpired:
                    errores.append(f"{lec['archivo']}: tardó más de 15 minutos")

    validar_preguntas(nivel, errores, avisos, ids_globales)

    for ej in nivel.get("ejercicios", []):
        for clave in ["archivo", "prueba", "solucion"]:
            if not (base / ej.get(clave, "_")).exists():
                errores.append(f"Ejercicio {ej.get('id')}: falta {clave} ({ej.get(clave)})")
        if any(not (base / ej.get(c, "_")).exists() for c in ["archivo", "prueba", "solucion"]):
            continue
        sol = ej_mod.ejecutar(nivel, ej, solucion=True)
        if sol["faltan"]:
            avisos.append(f"Ejercicio {ej['id']}: no se pudo probar (faltan servicios: {', '.join(sol['faltan'])})")
            continue
        if not sol["aprobado"]:
            fallos = [f"{n}: {m}" for n, ok, m in sol["resultados"] if not ok]
            errores.append(f"Ejercicio {ej['id']}: la SOLUCIÓN no pasa las pruebas -> {fallos}")
        alumno = ej_mod.ejecutar(nivel, ej, solucion=False)
        if alumno["aprobado"]:
            errores.append(f"Ejercicio {ej['id']}: el archivo del alumno YA pasa las pruebas sin hacer nada")
        if len(sol["resultados"]) < 2:
            avisos.append(f"Ejercicio {ej['id']}: tiene menos de 2 pruebas")

    caso = nivel.get("caso")
    if caso:
        if not (base / caso.get("archivo", "_")).exists():
            errores.append("Falta el archivo del caso práctico")
        if caso.get("referencia") and not (base / caso["referencia"]).exists():
            errores.append("Falta la solución de referencia del caso")
        rub = caso.get("rubrica", [])
        if len(rub) < 3 or any(not {"criterio", "descripcion", "max"} <= set(c) for c in rub):
            errores.append("La rúbrica del caso necesita al menos 3 criterios con criterio/descripcion/max")
    return errores, avisos


def main(n: int | None, ejecutar_lecciones: bool) -> int:
    from rich.console import Console

    console = Console()
    ids_globales: set = set()
    total_errores = 0
    for nivel in nv_mod.listar():
        if n is not None and nivel["nivel"] != n:
            # registrar ids de otros niveles para detectar duplicados globales
            for q in nv_mod.preguntas(nivel):
                ids_globales.add(q["id"])
            continue
        errores, avisos = validar_nivel(nivel, ejecutar_lecciones, ids_globales)
        estado = "[green]OK[/]" if not errores else f"[red]{len(errores)} error(es)[/]"
        console.print(f"[bold]Nivel {nivel['nivel']} · {nivel.get('titulo')}[/]: {estado}")
        for e in errores:
            console.print(f"  [red]✘[/] {e}")
        for a in avisos:
            console.print(f"  [yellow]![/] {a}")
        total_errores += len(errores)
    return 1 if total_errores else 0
