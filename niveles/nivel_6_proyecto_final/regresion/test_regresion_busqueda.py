"""Prueba de regresión de la búsqueda (lección 7). Compatible con pytest.

Una prueba de REGRESIÓN no mide si la búsqueda es buena: mide si sigue siendo TAN buena como el día en que
guardaste la "línea base". Si alguien cambia el modelo, olvida un prefijo o baja num_ctx, la prueba falla.

Dos pruebas, porque se complementan:
  1. hit@3 con el set de evaluación >= hit@3 de la línea base - MARGEN   (¿empeoró el resultado?)
  2. los vectores de unos textos fijos ≈ los guardados, con tolerancia    (¿cambió algo por dentro?)

Cómo ejecutarla:
  · desde la lección 7 (trae un mini-ejecutor, no necesitas instalar nada), o
  · con pytest:  uv add --dev pytest   y luego   uv run pytest niveles/nivel_6_proyecto_final/regresion -v

La configuración se lee de variables de entorno (así la lección puede "romperla" a propósito):
  N6_REG_PERFIL           perfil de la línea base: "bge-m3" (por defecto) o "nomic-embed-text"
  N6_REG_MODELO_CONSULTA  modelo con que se embeben las PREGUNTAS (por defecto, el del perfil)
  N6_REG_DIMENSIONES      recortar los vectores de las preguntas a N dimensiones (por defecto, no recortar)
  N6_REG_SIN_PREFIJOS     "1" = olvidar los prefijos search_document:/search_query: (por defecto, usarlos)
  N6_REG_NUM_CTX          num_ctx para los embeddings (por defecto, el de Ollama)
"""
import json
import os

import numpy as np

from comun import ARCHIVO_EVALUACION, cargar_documentos, trocear_documentos
from comun.config import DIR_SALIDAS
from comun.llm import cliente_ollama

ARCHIVO_LINEA_BASE = DIR_SALIDAS / "n6_linea_base_regresion.json"
MARGEN = 0.05        # cuánto puede bajar hit@3 sin que la prueba falle (0,05 = 5 puntos porcentuales)
TOLERANCIA = 1e-3    # diferencia máxima permitida en cada componente de un vector de referencia
PERFILES = {
    "bge-m3": {"modelo": "bge-m3", "prefijo_doc": "", "prefijo_consulta": ""},
    "nomic-embed-text": {"modelo": "nomic-embed-text", "prefijo_doc": "search_document: ",
                         "prefijo_consulta": "search_query: "},
}
# Un texto largo (más de 64 tokens, para notar si alguien corta los textos con num_ctx) y una consulta corta
TEXTOS_REFERENCIA = {
    "docs": ["Bebidas de autor. Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo; es la bebida más "
             "vendida de la cadena y cuesta $3.900. Eclipse: cold brew con agua tónica y piel de naranja, servido con "
             "hielo, $3.600. Polvo de Estrellas: latte con cacao, canela y chispas doradas comestibles, $3.700. "
             "Agujero Negro: doble espresso con un toque de chocolate amargo 85 %, $3.200."],
    "consultas": ["¿Qué código de cliente doy al llamar al soporte técnico?"],
}


def configuracion() -> dict:
    """El perfil elegido + lo que cambien las variables de entorno."""
    perfil = os.environ.get("N6_REG_PERFIL", "bge-m3")
    c = {"perfil": perfil, **PERFILES[perfil]}
    c["modelo_consulta"] = os.environ.get("N6_REG_MODELO_CONSULTA", c["modelo"])
    c["dimensiones"] = int(os.environ["N6_REG_DIMENSIONES"]) if os.environ.get("N6_REG_DIMENSIONES") else None
    if os.environ.get("N6_REG_SIN_PREFIJOS") == "1":
        c["prefijo_doc"] = c["prefijo_consulta"] = ""
    c["num_ctx"] = int(os.environ["N6_REG_NUM_CTX"]) if os.environ.get("N6_REG_NUM_CTX") else None
    return c


def _embed(modelo: str, textos: list[str], num_ctx: int | None = None, dimensiones: int | None = None) -> np.ndarray:
    extra = {"options": {"num_ctx": num_ctx}} if num_ctx else {}
    if dimensiones:
        extra["dimensions"] = dimensiones
    v = np.array(cliente_ollama.embed(model=modelo, input=textos, **extra).embeddings, dtype=np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def medir(c: dict) -> dict:
    """hit@3 sobre el set de evaluación (búsqueda exacta con numpy) y los vectores de referencia."""
    trozos = [t["texto"] for t in trocear_documentos(cargar_documentos())]
    preguntas = [p for p in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
                 if p.get("debe_contener")]
    docs = _embed(c["modelo"], [c["prefijo_doc"] + t for t in trozos], c["num_ctx"])
    consultas = _embed(c["modelo_consulta"], [c["prefijo_consulta"] + p["pregunta"] for p in preguntas],
                       c["num_ctx"], c["dimensiones"])
    if consultas.shape[1] != docs.shape[1]:
        raise AssertionError(f"Dimensiones distintas: documentos {docs.shape[1]} vs preguntas {consultas.shape[1]}")
    aciertos = 0
    for p, fila in zip(preguntas, consultas @ docs.T):
        top3 = [trozos[i] for i in np.argsort(-fila)[:3]]
        aciertos += any(p["debe_contener"].lower() in t.lower() for t in top3)
    ref_docs = _embed(c["modelo"], [c["prefijo_doc"] + t for t in TEXTOS_REFERENCIA["docs"]], c["num_ctx"])
    ref_cons = _embed(c["modelo_consulta"], [c["prefijo_consulta"] + t for t in TEXTOS_REFERENCIA["consultas"]],
                      c["num_ctx"], c["dimensiones"])
    return {"hit@3": aciertos / len(preguntas), "n": len(preguntas),
            "referencia": np.vstack([ref_docs[:, :64], ref_cons[:, :64]]).round(6).tolist()}  # 64 dims bastan


def guardar_linea_base(perfiles=("bge-m3",)) -> dict:
    """Mide la configuración ACTUAL (sin cambios de entorno) y la guarda como referencia."""
    base = json.loads(ARCHIVO_LINEA_BASE.read_text(encoding="utf-8")) if ARCHIVO_LINEA_BASE.exists() else {}
    for perfil in perfiles:
        base[perfil] = medir({"perfil": perfil, **PERFILES[perfil], "modelo_consulta": PERFILES[perfil]["modelo"],
                              "dimensiones": None, "num_ctx": None})
    ARCHIVO_LINEA_BASE.parent.mkdir(exist_ok=True)
    ARCHIVO_LINEA_BASE.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    return base


def _linea_base(perfil: str) -> dict:
    assert ARCHIVO_LINEA_BASE.exists(), "No hay línea base: ejecuta la lección 7 (la crea la primera vez)."
    base = json.loads(ARCHIVO_LINEA_BASE.read_text(encoding="utf-8"))
    assert perfil in base, f"La línea base no tiene el perfil {perfil}: créalo con guardar_linea_base(['{perfil}'])."
    return base[perfil]


_cache: dict = {}


def _medicion_actual() -> tuple[dict, dict]:
    c = configuracion()
    clave = json.dumps(c, sort_keys=True)
    if clave not in _cache:
        _cache[clave] = medir(c)
    return c, _cache[clave]


def test_hit3_no_baja_de_la_linea_base():
    c, actual = _medicion_actual()
    base = _linea_base(c["perfil"])
    minimo = base["hit@3"] - MARGEN
    assert actual["hit@3"] >= minimo - 1e-9, (
        f"hit@3 bajó: {actual['hit@3']:.1%} < línea base {base['hit@3']:.1%} - margen {MARGEN:.0%}. "
        "¿Cambiaste el modelo, los prefijos, num_ctx o el troceado?"
    )


def test_vectores_de_referencia_iguales_con_tolerancia():
    c, actual = _medicion_actual()
    base = _linea_base(c["perfil"])
    a, b = np.array(actual["referencia"]), np.array(base["referencia"])
    assert a.shape == b.shape, f"Forma distinta: {a.shape} vs {b.shape}"
    diferencia = float(np.abs(a - b).max())
    assert np.allclose(a, b, atol=TOLERANCIA), (
        f"Los vectores de referencia cambiaron (diferencia máxima {diferencia:.4f} > tolerancia {TOLERANCIA}). "
        "Algo cambió en cómo se calculan los embeddings."
    )
