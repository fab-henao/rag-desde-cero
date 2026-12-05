"""Endpoints de la estación MI PROGRESO Y PRÁCTICA.

Reutiliza el motor del curso (curso/) para que web y terminal compartan el MISMO progreso.json:

    curso.progreso    cargar / guardar / nivel / registrar_fallo / registrar_acierto_repaso
    curso.niveles     listar / preguntas / resumen / UMBRAL_APROBADO / PESOS / buscar_ejercicio
    curso.preguntas   elegir_estratificado / respuesta_correcta_texto
    curso.ejercicios  ejecutar (el corrector real; aquí corre en un subproceso con tiempo límite)

Endpoints (todos bajo /api):
    GET  /progreso                       resumen por nivel, historial, diagnóstico, repaso, temas, siguiente paso
    POST /practica/iniciar               {tipo: quiz|examen|diagnostico|repaso, nivel?, n?, forzar?}
    POST /practica/responder             {sesion, id_pregunta, respuesta}
    POST /practica/terminar              {sesion}
    GET  /ejercicios/{nivel}             lista de ejercicios con estado, archivo y nombres de las pruebas
    POST /ejercicios/{id}/corregir       ejecuta las pruebas reales y registra el intento como el CLI
    GET  /ejercicios/{id}/pista          revela la siguiente pista (?solo_ver=true: solo las ya vistas)
    GET  /caso/{nivel}                   enunciado del caso práctico (markdown), rúbrica y estado

Para pruebas: la variable de entorno LAB_PROGRESO=<ruta> hace que ESTE proceso use otro progreso.json.
"""
from __future__ import annotations

import ast
import json
import os
import random
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from comun.config import RAIZ
from curso import niveles as nv_mod
from curso import progreso as pg
from curso.preguntas import elegir_estratificado, respuesta_correcta_texto

from laboratorio.compartido import ErrorLab

router = APIRouter(tags=["progreso"])

if os.getenv("LAB_PROGRESO"):
    pg.ARCHIVO = Path(os.environ["LAB_PROGRESO"]).resolve()

_CANDADO = threading.RLock()  # una escritura de progreso.json a la vez dentro del servidor
_SESIONES: dict[str, dict] = {}
_MAX_SESIONES = 200
_HORAS_SESION = 8
N_QUIZ = 8      # igual que `uv run curso quiz` (--n 8)
N_REPASO = 10   # igual que `uv run curso repaso` (--n 10)
TIEMPO_CORRECTOR = 240  # segundos


# ----------------------------------------------------------------------------------------------
# utilidades
# ----------------------------------------------------------------------------------------------
def _error(mensaje: str, como: str = "", estado: int = 400) -> ErrorLab:
    return ErrorLab(mensaje, como, "curso", estado)


def _niveles() -> list[dict]:
    try:
        return nv_mod.listar()
    except Exception as exc:  # noqa: BLE001 - un nivel.json a medio escribir no debe tumbar la estación
        raise _error(f"No pude leer los niveles del curso ({type(exc).__name__}: {exc}).",
                     "Revisa que cada niveles/*/nivel.json sea un JSON válido.", 500) from exc


def _nivel(n: int) -> dict:
    for nv in _niveles():
        if nv["nivel"] == n:
            return nv
    raise _error(f"No existe el nivel {n}.", "Elige uno de los niveles que aparecen en el panel.", 404)


def _preguntas(nv: dict) -> list[dict]:
    try:
        return nv_mod.preguntas(nv)
    except Exception as exc:  # noqa: BLE001
        raise _error(f"No pude leer las preguntas del nivel {nv['nivel']} ({type(exc).__name__}).",
                     f"Revisa niveles/{nv['_dir'].name}/preguntas.json.", 500) from exc


def _preguntas_seguras(nv: dict) -> list[dict]:
    try:
        return nv_mod.preguntas(nv)
    except Exception:  # noqa: BLE001
        return []


def _ejercicio(id_ejercicio: str) -> tuple[dict, dict]:
    for nv in _niveles():
        for ej in nv.get("ejercicios", []):
            if ej["id"] == id_ejercicio:
                return nv, ej
    raise _error(f"No existe el ejercicio {id_ejercicio}.", "Elige uno de la lista de ejercicios del nivel.", 404)


def _cargar() -> dict:
    try:
        p = pg.cargar()
    except json.JSONDecodeError as exc:
        raise _error("Tu progreso.json está dañado (no es un JSON válido).",
                     f"Ábrelo en VS Code ({pg.ARCHIVO}) y corrige el error, o renómbralo para empezar de cero.", 500) from exc
    p.setdefault("diagnostico", [])
    p.setdefault("niveles", {})
    p.setdefault("repaso", {})
    return p


def _desbloqueado(n: int, p: dict, niveles: list[dict]) -> bool:
    """Misma regla que curso.cli.desbloqueado: el examen del nivel anterior aprobado (≥ UMBRAL_APROBADO)."""
    if n <= 0:
        return True
    previos = [nv for nv in niveles if nv["nivel"] < n]
    if not previos:
        return True
    anterior = max(previos, key=lambda d: d["nivel"])
    return any(r.get("aprobado") for r in pg.nivel(p, anterior["nivel"])["examen"])


def _normalizar(texto: Any) -> str:
    """Igual que curso.preguntas._normalizar: sin mayúsculas, tildes ni espacios repetidos."""
    texto = unicodedata.normalize("NFD", str(texto).strip().lower())
    return " ".join("".join(c for c in texto if unicodedata.category(c) != "Mn").split())


def _rel(ruta: Path) -> str:
    try:
        return ruta.resolve().relative_to(RAIZ).as_posix()
    except ValueError:
        return str(ruta)


def _limpiar_sesiones() -> None:
    limite = time.time() - _HORAS_SESION * 3600
    for sid in [s for s, d in _SESIONES.items() if d["creada"] < limite]:
        _SESIONES.pop(sid, None)
    while len(_SESIONES) > _MAX_SESIONES:
        _SESIONES.pop(min(_SESIONES, key=lambda s: _SESIONES[s]["creada"]))


# ----------------------------------------------------------------------------------------------
# corrección de preguntas (mismas reglas que curso.preguntas.hacer_pregunta)
# ----------------------------------------------------------------------------------------------
def _validar(q: dict, r: Any) -> Any:
    """Convierte la respuesta del navegador al formato de corrección. Lanza ValueError si no tiene sentido."""
    t = q["tipo"]
    if t == "opcion_multiple":
        i = int(r)
        if isinstance(r, bool) or not 0 <= i < len(q["opciones"]):
            raise ValueError("índice fuera de rango")
        return i
    if t == "verdadero_falso":
        if isinstance(r, bool):
            return r
        if isinstance(r, str) and r.strip().lower()[:1] in {"v", "f", "t"}:
            return r.strip().lower()[:1] in {"v", "t"}
        raise ValueError("se esperaba true/false")
    if t == "multiple_respuesta":
        if not isinstance(r, list) or not r:
            raise ValueError("se esperaba una lista de índices")
        idx = sorted({int(x) for x in r})
        if any(not 0 <= i < len(q["opciones"]) for i in idx):
            raise ValueError("índice fuera de rango")
        return idx
    if t == "numerica":
        if isinstance(r, bool):
            raise ValueError("se esperaba un número")
        return float(str(r).strip().replace(",", "."))
    if t == "ordenar":
        n = len(q["elementos"])
        if not isinstance(r, list) or sorted(int(x) for x in r) != list(range(n)):
            raise ValueError(f"se esperaba una permutación de 0..{n - 1}")
        return [int(x) for x in r]
    if t == "completar":
        texto = str(r or "").strip()
        if not texto:
            raise ValueError("respuesta vacía")
        return texto
    raise ValueError(f"tipo de pregunta desconocido: {t}")


def _es_correcta(q: dict, r: Any) -> bool:
    t = q["tipo"]
    if t == "opcion_multiple":
        return r == q["correcta"]
    if t == "verdadero_falso":
        return r == q["correcta"]
    if t == "multiple_respuesta":
        return r == sorted(q["correctas"])
    if t == "numerica":
        return abs(r - float(q["respuesta"])) <= float(q.get("tolerancia", 0.01))
    if t == "ordenar":
        return r == list(range(len(q["elementos"])))
    if t == "completar":
        return _normalizar(r) in {_normalizar(x) for x in q["respuestas_aceptadas"]}
    return False


def _texto_respuesta(q: dict, r: Any) -> str:
    if r is None:
        return "(sin responder)"
    t = q["tipo"]
    if t == "opcion_multiple":
        return q["opciones"][r]
    if t == "verdadero_falso":
        return "Verdadero" if r else "Falso"
    if t == "multiple_respuesta":
        return " · ".join(q["opciones"][i] for i in r)
    if t == "numerica":
        return f"{r:g}"
    if t == "ordenar":
        return " → ".join(q["elementos"][i] for i in r)
    return str(r)


def _pregunta_publica(q: dict) -> dict:
    """La pregunta SIN la respuesta. Los elementos de 'ordenar' van mezclados con su índice original."""
    pub = {k: q[k] for k in ("id", "tipo", "tema", "dificultad", "pregunta", "codigo") if k in q}
    pub["nivel"] = q.get("_nivel")
    pub.setdefault("tema", "general")
    if q["tipo"] in ("opcion_multiple", "multiple_respuesta"):
        pub["opciones"] = list(q["opciones"])
    if q["tipo"] == "ordenar":
        orden = list(range(len(q["elementos"])))
        while len(orden) > 1 and orden == sorted(orden):
            random.shuffle(orden)
        pub["elementos"] = [{"indice": i, "texto": q["elementos"][i]} for i in orden]
    return pub


def _detalle_correccion(q: dict, r: Any) -> dict:
    d = {
        "id": q["id"], "tipo": q["tipo"], "tema": q.get("tema", "general"), "nivel": q.get("_nivel"),
        "pregunta": q["pregunta"], "correcto": r is not None and _es_correcta(q, r),
        "tu_respuesta": _texto_respuesta(q, r), "respuesta_correcta": respuesta_correcta_texto(q),
        "explicacion": q.get("explicacion", ""), "respondida": r is not None,
    }
    t = q["tipo"]
    if t == "opcion_multiple":
        d["correcta_indices"] = [q["correcta"]]
    elif t == "multiple_respuesta":
        d["correcta_indices"] = sorted(q["correctas"])
    elif t == "verdadero_falso":
        d["correcta_valor"] = bool(q["correcta"])
    elif t == "ordenar":
        d["orden_correcto"] = list(q["elementos"])
    return d


# ----------------------------------------------------------------------------------------------
# GET /progreso
# ----------------------------------------------------------------------------------------------
def _siguiente_paso(p: dict, niveles: list[dict], resumenes: dict[int, dict]) -> dict:
    """Misma lógica que el panel "Siguiente paso" de `uv run curso`."""
    if not p["diagnostico"]:
        return {"accion": "diagnostico", "nivel": None, "texto": "Empieza midiendo tu punto de partida con el test diagnóstico.",
                "comando": "uv run curso diagnostico"}
    for nv in niveles:
        r = resumenes[nv["nivel"]]
        if r["completo"]:
            continue
        n = nv["nivel"]
        if r["quiz"] == 0:
            return {"accion": "quiz", "nivel": n, "texto": f"Lee la teoría del nivel {n} y luego haz el quiz de práctica.",
                    "comando": f"uv run curso leer {n}"}
        if r["ejercicios_hechos"] < r["ejercicios_total"]:
            return {"accion": "ejercicios", "nivel": n, "texto": f"Resuelve los ejercicios de código del nivel {n}.",
                    "comando": f"uv run curso ejercicios {n}"}
        if nv.get("caso") and not r["caso_hecho"]:
            return {"accion": "caso", "nivel": n, "texto": f"Haz el caso práctico del nivel {n}.", "comando": f"uv run curso caso {n}"}
        return {"accion": "examen", "nivel": n, "texto": f"¡Listo para el examen del nivel {n}! Necesitas 90 % para aprobar.",
                "comando": f"uv run curso examen {n}"}
    return {"accion": "diagnostico", "nivel": None,
            "texto": "¡Terminaste el curso! Repite el diagnóstico para ver cuánto mejoraste.", "comando": "uv run curso diagnostico"}


@router.get("/progreso")
def obtener_progreso():
    with _CANDADO:
        p = _cargar()
    niveles = _niveles()
    banco: dict[str, dict] = {}
    salida_niveles, historial, resumenes = [], [], {}
    total_diag = 0
    for nv in niveles:
        n = nv["nivel"]
        datos = pg.nivel(p, n)
        r = nv_mod.resumen(nv, datos)
        resumenes[n] = r
        qs = _preguntas_seguras(nv)
        for q in qs:
            banco[q["id"]] = q
        usos = {u: sum(1 for q in qs if u in q.get("uso", [])) for u in ("quiz", "examen", "diagnostico")}
        total_diag += usos["diagnostico"]
        caso = nv.get("caso")
        salida_niveles.append({
            "nivel": n, "titulo": nv.get("titulo", f"Nivel {n}"), "descripcion": nv.get("descripcion", ""),
            "insignia": nv.get("insignia", f"Nivel {n}"), "horas_estimadas": nv.get("horas_estimadas"),
            "carpeta": f"niveles/{nv['_dir'].name}", "desbloqueado": _desbloqueado(n, p, niveles),
            "resumen": r,
            "examen_cfg": {"num_preguntas": nv.get("examen", {}).get("num_preguntas", 12),
                           "minutos": nv.get("examen", {}).get("minutos", 20)},
            "n_preguntas": usos,
            "quiz": datos["quiz"], "examen": datos["examen"],
            "ejercicios": [{"id": e["id"], "titulo": e.get("titulo", e["id"]), "puntos": e.get("puntos", 10),
                            "obligatorio": e.get("obligatorio", True),
                            "aprobado": bool(datos["ejercicios"].get(e["id"], {}).get("aprobado")),
                            "intentos": datos["ejercicios"].get(e["id"], {}).get("intentos", 0)}
                           for e in nv.get("ejercicios", [])],
            "caso": {"tiene": bool(caso), "hecho": datos.get("caso") is not None, "registro": datos.get("caso")},
        })
        for tipo in ("quiz", "examen"):
            for intento in datos[tipo]:
                historial.append({"tipo": tipo, "nivel": n, "fecha": intento.get("fecha", ""), "puntaje": intento.get("puntaje", 0),
                                  "aprobado": intento.get("aprobado"), "minutos": intento.get("minutos")})
    historial.sort(key=lambda h: h["fecha"])

    repaso = []
    for qid, reg in p["repaso"].items():
        q = banco.get(qid)
        repaso.append({
            "id": qid, "fallos": reg.get("fallos", 0), "aciertos_seguidos": reg.get("aciertos_seguidos", 0),
            "nivel": q.get("_nivel") if q else None, "tema": q.get("tema", "general") if q else "?",
            "pregunta": q["pregunta"] if q else "(esta pregunta ya no existe en el banco)", "existe": q is not None,
        })
    repaso.sort(key=lambda r: (-r["fallos"], r["id"]))

    temas = []
    for clave, reg in p.get("temas_web", {}).items():
        nivel_txt, _, tema = clave.partition("|")
        temas.append({"nivel": int(nivel_txt) if nivel_txt.isdigit() else None, "tema": tema,
                      "aciertos": reg.get("aciertos", 0), "total": reg.get("total", 0)})
    fallos_tema: dict[str, int] = {}
    for r in repaso:
        if r["existe"]:
            clave = f"{r['nivel']}|{r['tema']}"
            fallos_tema[clave] = fallos_tema.get(clave, 0) + 1

    diag = p["diagnostico"]
    return {
        "archivo": str(pg.ARCHIVO), "inicio": p.get("inicio"),
        "umbral": nv_mod.UMBRAL_APROBADO, "pesos": nv_mod.PESOS,
        "niveles": salida_niveles,
        "historial": historial,
        "diagnostico": {"intentos": diag, "inicial": diag[0] if diag else None, "ultimo": diag[-1] if len(diag) > 1 else None,
                        "n_preguntas": total_diag},
        "repaso": repaso,
        "temas": sorted(temas, key=lambda t: (t["nivel"] if t["nivel"] is not None else 99, t["tema"])),
        "pendientes_repaso_por_tema": fallos_tema,
        "siguiente": _siguiente_paso(p, niveles, resumenes),
        "completos": sum(1 for r in resumenes.values() if r["completo"]),
    }


# ----------------------------------------------------------------------------------------------
# práctica: iniciar / responder / terminar
# ----------------------------------------------------------------------------------------------
class PeticionIniciar(BaseModel):
    tipo: Literal["quiz", "examen", "diagnostico", "repaso"]
    nivel: int | None = None
    n: int | None = Field(None, ge=1, le=60)
    forzar: bool = False


@router.post("/practica/iniciar")
def iniciar_practica(pet: PeticionIniciar):
    with _CANDADO:
        p = _cargar()
    niveles = _niveles()
    minutos = None
    titulo = ""
    nv = None
    if pet.tipo in ("quiz", "examen"):
        if pet.nivel is None:
            raise _error("Falta el nivel.", "Elige un nivel antes de empezar.", 422)
        nv = _nivel(pet.nivel)
    if pet.tipo == "quiz":
        pool = [q for q in _preguntas(nv) if "quiz" in q.get("uso", [])]
        preguntas = elegir_estratificado(pool, pet.n or N_QUIZ)
        titulo = f"Quiz de práctica · Nivel {nv['nivel']}: {nv['titulo']}"
    elif pet.tipo == "examen":
        if not _desbloqueado(nv["nivel"], p, niveles) and not pet.forzar:
            raise _error(f"El nivel {nv['nivel']} está bloqueado.",
                         "Aprueba antes el examen del nivel anterior con al menos 90 % (o marca «ya domino el tema» para forzarlo).", 403)
        cfg = nv.get("examen", {})
        pool = [q for q in _preguntas(nv) if "examen" in q.get("uso", [])]
        preguntas = elegir_estratificado(pool, pet.n or cfg.get("num_preguntas", 12))
        minutos = cfg.get("minutos", 20)
        titulo = f"Examen · Nivel {nv['nivel']}: {nv['titulo']}"
    elif pet.tipo == "diagnostico":
        preguntas = [q for x in niveles for q in _preguntas_seguras(x) if "diagnostico" in q.get("uso", [])]
        preguntas.sort(key=lambda q: (q["_nivel"], q["id"]))  # mismas preguntas y orden siempre: compara antes/después
        titulo = f"Test diagnóstico · {len(preguntas)} preguntas de todos los niveles"
    else:  # repaso
        banco = {q["id"]: q for x in niveles for q in _preguntas_seguras(x)}
        ids = [i for i in p["repaso"] if i in banco]
        ids.sort(key=lambda i: -p["repaso"][i]["fallos"])
        preguntas = [banco[i] for i in ids[: pet.n or N_REPASO]]
        random.shuffle(preguntas)
        titulo = f"Repaso · {len(preguntas)} pregunta(s) que fallaste antes"
    if not preguntas:
        mensajes = {
            "quiz": ("Este nivel todavía no tiene preguntas de quiz.", "Prueba con otro nivel."),
            "examen": ("Este nivel todavía no tiene preguntas de examen.", "Prueba con otro nivel."),
            "diagnostico": ("Aún no hay preguntas de diagnóstico.", "Vuelve cuando los niveles tengan su preguntas.json."),
            "repaso": ("No tienes preguntas pendientes de repaso. 👌", "Las preguntas que falles en quizzes y exámenes aparecerán aquí."),
        }
        raise _error(*mensajes[pet.tipo], 404)

    with _CANDADO:
        _limpiar_sesiones()
        sid = uuid.uuid4().hex[:12]
        _SESIONES[sid] = {
            "id": sid, "tipo": pet.tipo, "nivel": nv["nivel"] if nv else None, "titulo": titulo,
            "preguntas": {q["id"]: q for q in preguntas}, "orden": [q["id"] for q in preguntas],
            "respuestas": {}, "creada": time.time(), "minutos": minutos, "resultado": None,
            "insignia": nv.get("insignia") if nv else None,
        }
    return {
        "sesion": sid, "tipo": pet.tipo, "nivel": nv["nivel"] if nv else None, "titulo": titulo,
        "feedback_inmediato": pet.tipo in ("quiz", "repaso"), "minutos": minutos, "umbral": nv_mod.UMBRAL_APROBADO,
        "total": len(preguntas), "preguntas": [_pregunta_publica(q) for q in preguntas],
    }


def _sesion(sid: str) -> dict:
    s = _SESIONES.get(sid)
    if not s:
        raise _error("Esa sesión de práctica ya no existe (¿reiniciaste el servidor?).",
                     "Empieza una nueva desde la pestaña Práctica. Lo que no terminaste no se guardó.", 404)
    return s


class PeticionResponder(BaseModel):
    sesion: str
    id_pregunta: str
    respuesta: Any = None


@router.post("/practica/responder")
def responder(pet: PeticionResponder):
    with _CANDADO:
        s = _sesion(pet.sesion)
        if s["resultado"] is not None:
            raise _error("Esta práctica ya terminó.", "Empieza una nueva.", 409)
        q = s["preguntas"].get(pet.id_pregunta)
        if not q:
            raise _error(f"La pregunta {pet.id_pregunta} no es de esta sesión.", "", 404)
        inmediato = s["tipo"] in ("quiz", "repaso")
        if inmediato and pet.id_pregunta in s["respuestas"]:
            r = s["respuestas"][pet.id_pregunta]
            return {**_detalle_correccion(q, r), "ya_respondida": True, "registrada": True}
        try:
            r = _validar(q, pet.respuesta)
        except (TypeError, ValueError) as exc:
            raise _error(f"Respuesta no válida para una pregunta de tipo «{q['tipo']}»: {exc}.",
                         "Revisa lo que escribiste (en las numéricas usa solo números, p. ej. 0.5).", 422) from exc
        s["respuestas"][pet.id_pregunta] = r
        respondidas = len(s["respuestas"])
    if inmediato:
        return {**_detalle_correccion(q, r), "registrada": True, "respondidas": respondidas, "total": len(s["orden"])}
    return {"registrada": True, "respondidas": respondidas, "total": len(s["orden"])}


class PeticionTerminar(BaseModel):
    sesion: str


@router.post("/practica/terminar")
def terminar(pet: PeticionTerminar):
    with _CANDADO:
        s = _sesion(pet.sesion)
        if s["resultado"] is not None:
            return s["resultado"]
        preguntas = [s["preguntas"][i] for i in s["orden"]]
        detalle = [_detalle_correccion(q, s["respuestas"].get(q["id"])) for q in preguntas]
        aciertos = sum(d["correcto"] for d in detalle)
        total = len(detalle)
        puntaje = aciertos / total if total else 0.0
        minutos = round((time.time() - s["creada"]) / 60, 1)
        umbral = nv_mod.UMBRAL_APROBADO
        aprobado = None
        extra: dict = {}

        p = _cargar()
        if s["tipo"] in ("quiz", "examen"):
            for q, d in zip(preguntas, detalle):
                if not d["correcto"]:
                    pg.registrar_fallo(p, q["id"])
            registro: dict = {"fecha": pg.ahora(), "puntaje": puntaje}
            if s["tipo"] == "examen":
                aprobado = puntaje >= umbral
                registro.update({"aprobado": aprobado, "minutos": minutos})
            pg.nivel(p, s["nivel"])[s["tipo"]].append(registro)
            if aprobado:
                siguientes = [nv["nivel"] for nv in _niveles() if nv["nivel"] > s["nivel"]]
                extra["desbloquea"] = min(siguientes) if siguientes else None
        elif s["tipo"] == "diagnostico":
            por_nivel: dict[str, list[bool]] = {}
            for d in detalle:
                por_nivel.setdefault(str(d["nivel"]), []).append(d["correcto"])
            p["diagnostico"].append({"fecha": pg.ahora(), "puntaje": puntaje,
                                     "por_nivel": {k: sum(v) / len(v) for k, v in por_nivel.items()}})
            extra["por_nivel"] = {k: sum(v) / len(v) for k, v in por_nivel.items()}
            extra["primero"] = p["diagnostico"][0]
        else:  # repaso: igual que cmd_repaso, en el orden en que se mostraron
            dominadas = []
            for q, d in zip(preguntas, detalle):
                if d["correcto"]:
                    if pg.registrar_acierto_repaso(p, q["id"]):
                        dominadas.append(q["id"])
                        d["dominada"] = True
                else:
                    pg.registrar_fallo(p, q["id"])
            for d in detalle:
                reg = p["repaso"].get(d["id"])
                d["aciertos_seguidos"] = reg["aciertos_seguidos"] if reg else None
            extra["dominadas"] = dominadas

        # Aciertos por tema (extra del laboratorio: el CLI no guarda el detalle por tema; lo ignora sin problema).
        temas_web = p.setdefault("temas_web", {})
        for d in detalle:
            clave = f"{d['nivel']}|{d['tema']}"
            t = temas_web.setdefault(clave, {"aciertos": 0, "total": 0})
            t["aciertos"] += int(d["correcto"])
            t["total"] += 1
        pg.guardar(p)

        por_tema: dict[str, list[bool]] = {}
        for d in detalle:
            por_tema.setdefault(d["tema"], []).append(d["correcto"])
        resultado = {
            "sesion": s["id"], "tipo": s["tipo"], "nivel": s["nivel"], "titulo": s["titulo"],
            "aciertos": aciertos, "total": total, "puntaje": puntaje, "umbral": umbral, "aprobado": aprobado,
            "minutos": minutos, "minutos_sugeridos": s["minutos"], "insignia": s["insignia"],
            "sin_responder": sum(1 for d in detalle if not d["respondida"]),
            "por_tema": sorted(({"tema": k, "aciertos": sum(v), "total": len(v)} for k, v in por_tema.items()),
                               key=lambda t: t["aciertos"] / t["total"]),
            "revision": detalle, "quedan_repaso": len(p["repaso"]), "guardado_en": str(pg.ARCHIVO), **extra,
        }
        s["resultado"] = resultado
    return resultado


# ----------------------------------------------------------------------------------------------
# ejercicios
# ----------------------------------------------------------------------------------------------
def _info_pruebas(ruta: Path) -> dict:
    """Lee (sin ejecutar) los nombres de las pruebas test_* y la lista REQUIERE del archivo de pruebas."""
    info = {"pruebas": [], "requiere": [], "doc": ""}
    try:
        arbol = ast.parse(ruta.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return info
    info["doc"] = ast.get_docstring(arbol) or ""
    for nodo in arbol.body:
        if isinstance(nodo, ast.FunctionDef) and nodo.name.startswith("test_"):
            info["pruebas"].append({"nombre": nodo.name, "legible": nodo.name.removeprefix("test_").replace("_", " "),
                                    "doc": ast.get_docstring(nodo) or ""})
        elif isinstance(nodo, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "REQUIERE" for t in nodo.targets):
            try:
                info["requiere"] = list(ast.literal_eval(nodo.value))
            except Exception:  # noqa: BLE001
                pass
    info["pruebas"].sort(key=lambda t: t["nombre"])  # ejecutar() las corre en orden alfabético
    return info


def _ficha_ejercicio(nv: dict, ej: dict, datos: dict) -> dict:
    base: Path = nv["_dir"]
    archivo = (base / ej["archivo"]).resolve()
    reg = datos["ejercicios"].get(ej["id"], {})
    pistas = ej.get("pistas", [])
    usadas = min(datos["pistas"].get(ej["id"], 0), len(pistas))
    return {
        "id": ej["id"], "nivel": nv["nivel"], "titulo": ej.get("titulo", ej["id"]), "descripcion": ej.get("descripcion", ""),
        "puntos": ej.get("puntos", 10), "obligatorio": ej.get("obligatorio", True),
        "archivo": _rel(archivo), "ruta_absoluta": str(archivo), "existe": archivo.is_file(),
        "vscode": "vscode://file/" + archivo.as_posix(),
        "estado": {"aprobado": bool(reg.get("aprobado")), "intentos": reg.get("intentos", 0), "fecha": reg.get("fecha")},
        "pistas_total": len(pistas), "pistas_usadas": usadas, "pistas_vistas": pistas[:usadas],
        "comando": f"uv run curso ejercicio {ej['id']}",
        **_info_pruebas(base / ej["prueba"]),
    }


@router.get("/ejercicios/{nivel}")
def listar_ejercicios(nivel: int):
    nv = _nivel(nivel)
    with _CANDADO:
        p = _cargar()
    datos = pg.nivel(p, nivel)
    return {"nivel": nivel, "titulo": nv.get("titulo", ""), "carpeta": f"niveles/{nv['_dir'].name}",
            "ejercicios": [_ficha_ejercicio(nv, ej, datos) for ej in nv.get("ejercicios", [])]}


_MARCA = "@@RESULTADO_LAB@@"
_SCRIPT_CORRECTOR = f"""
import json, sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from curso import ejercicios, niveles
nv, ej = niveles.buscar_ejercicio(sys.argv[1])
r = ejercicios.ejecutar(nv, ej)
print()
print("{_MARCA}" + json.dumps(r, ensure_ascii=False, default=str))
"""


@router.post("/ejercicios/{id_ejercicio}/corregir")
def corregir_ejercicio(id_ejercicio: str):
    nv, ej = _ejercicio(id_ejercicio)
    t0 = time.perf_counter()
    entorno = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SCRIPT_CORRECTOR, id_ejercicio], cwd=str(RAIZ), env=entorno,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIEMPO_CORRECTOR,
        )
    except subprocess.TimeoutExpired as exc:
        raise _error(f"Las pruebas tardaron más de {TIEMPO_CORRECTOR} s y las detuve.",
                     "¿Tienes un bucle infinito (while sin salida)? ¿Ollama está muy lento? Revisa tu código y vuelve a intentarlo.", 408) from exc
    ms = round((time.perf_counter() - t0) * 1000)
    salida, _, resto = proc.stdout.rpartition(_MARCA)
    if not _ or not resto.strip():
        detalle = (proc.stderr or proc.stdout or "").strip()[-1500:]
        raise _error("El corrector no pudo terminar.", f"Detalle técnico: {detalle or 'sin salida'}", 500)
    r = json.loads(resto.strip().splitlines()[0])
    resultados = [{"nombre": n, "legible": n.removeprefix("test_").replace("_", " "), "ok": bool(ok), "mensaje": msg}
                  for n, ok, msg in r.get("resultados", [])]
    respuesta = {
        "id": ej["id"], "nivel": nv["nivel"], "aprobado": bool(r.get("aprobado")), "faltan": r.get("faltan", []),
        "resultados": resultados, "pasan": sum(x["ok"] for x in resultados), "total": len(resultados),
        "salida": salida.strip()[-4000:], "ms": ms, "registrado": False,
    }
    if r.get("faltan"):  # igual que el CLI: si falta un servicio no cuenta como intento
        respuesta["como_arreglar"] = "Arranca Ollama y/o Qdrant (INICIAR.bat o 'docker compose up -d') y vuelve a intentarlo."
        return respuesta
    with _CANDADO:
        p = _cargar()
        reg = pg.nivel(p, nv["nivel"])["ejercicios"].setdefault(ej["id"], {"aprobado": False, "intentos": 0})
        reg["intentos"] = reg.get("intentos", 0) + 1
        primera_vez = False
        if respuesta["aprobado"] and not reg.get("aprobado"):
            reg["aprobado"] = True
            reg["fecha"] = pg.ahora()
            primera_vez = True
        pg.guardar(p)
    respuesta.update({"registrado": True, "intentos": reg["intentos"], "aprobado_registrado": bool(reg.get("aprobado")),
                      "primera_vez": primera_vez})
    return respuesta


@router.get("/ejercicios/{id_ejercicio}/pista")
def pista(id_ejercicio: str, solo_ver: bool = False):
    nv, ej = _ejercicio(id_ejercicio)
    pistas = ej.get("pistas", [])
    with _CANDADO:
        p = _cargar()
        datos = pg.nivel(p, nv["nivel"])
        usadas = min(datos["pistas"].get(ej["id"], 0), len(pistas))
        nueva = False
        if not solo_ver and usadas < len(pistas):  # igual que `uv run curso pista`: queda registrada
            usadas += 1
            datos["pistas"][ej["id"]] = usadas
            pg.guardar(p)
            nueva = True
    return {"id": ej["id"], "total": len(pistas), "usadas": usadas, "quedan": len(pistas) - usadas,
            "pistas": pistas[:usadas], "nueva": nueva}


# ----------------------------------------------------------------------------------------------
# caso práctico
# ----------------------------------------------------------------------------------------------
@router.get("/caso/{nivel}")
def caso(nivel: int):
    nv = _nivel(nivel)
    c = nv.get("caso")
    if not c:
        return {"nivel": nivel, "tiene": False}
    ruta = nv["_dir"] / c.get("archivo", "caso_practico.md")
    texto = ruta.read_text(encoding="utf-8") if ruta.is_file() else ""
    with _CANDADO:
        p = _cargar()
    registro = pg.nivel(p, nivel).get("caso")
    respuesta = nv["_dir"] / "respuestas" / "caso.md"
    return {
        "nivel": nivel, "tiene": True, "titulo": nv.get("titulo", ""), "markdown": texto, "archivo": _rel(ruta),
        "entregables": c.get("entregables", []), "rubrica": c.get("rubrica", []),
        "max": sum(x.get("max", 0) for x in c.get("rubrica", [])),
        "respuesta": {"archivo": _rel(respuesta), "ruta_absoluta": str(respuesta.resolve()), "existe": respuesta.is_file(),
                      "vscode": "vscode://file/" + respuesta.resolve().as_posix()},
        "registro": registro,
        "comandos": {"plantilla": f"uv run curso caso {nivel}", "evaluar": f"uv run curso caso {nivel} --evaluar",
                     "autoevaluar": f"uv run curso caso {nivel} --autoevaluar"},
    }
