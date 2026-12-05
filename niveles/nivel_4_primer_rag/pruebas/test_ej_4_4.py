"""Pruebas del ejercicio 4.4 · rag_completo (usa Ollama y Qdrant de verdad).

Usa preguntas reales de datos/evaluacion.json y comprueba hechos clave (sin
distinguir mayúsculas ni tildes) y las fuentes recuperadas, no frases exactas.
"""
import json
import unicodedata

from comun.config import ARCHIVO_EVALUACION

REQUIERE = ["ollama", "qdrant"]

EVALUACION = {q["id"]: q for q in json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]}
_INDEXADO: dict[str, int] = {}


def _normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFD", str(texto).lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def _preparar(m) -> None:
    """Indexa una sola vez por corrección (las pruebas comparten la colección)."""
    if "n" not in _INDEXADO:
        _INDEXADO["n"] = m.indexar_corpus()


def _preguntar(m, id_pregunta: str) -> tuple[dict, dict]:
    _preparar(m)
    q = EVALUACION[id_pregunta]
    r = m.rag_completo(q["pregunta"])
    assert isinstance(r, dict), f"rag_completo debe devolver un diccionario y devolvió {type(r).__name__}."
    assert "respuesta" in r and "fuentes" in r, "El diccionario debe tener las claves 'respuesta' y 'fuentes'."
    assert isinstance(r["respuesta"], str), "'respuesta' debe ser un string (¿usaste stream=True sin querer?)."
    assert isinstance(r["fuentes"], list), "'fuentes' debe ser una lista de nombres de archivo."
    return q, r


def test_a_indexar_corpus_llena_la_coleccion(m):
    from comun import cliente_qdrant

    _preparar(m)
    n = _INDEXADO["n"]
    assert isinstance(n, int) and n >= 20, (
        f"indexar_corpus debe devolver el número de trozos indexados (con tamano=600 son unos 40). Devolvió {n!r}."
    )
    qc = cliente_qdrant()
    assert qc.collection_exists(m.COLECCION), f"No existe la colección {m.COLECCION!r} en Qdrant."
    assert m.COLECCION.startswith("n4_"), "En este nivel la colección debe empezar por 'n4_'."
    puntos = qc.count(m.COLECCION).count
    assert puntos == n, f"La colección tiene {puntos} puntos pero dijiste que indexaste {n}. ¿Usaste recrear=True?"


def test_b_fuentes_unicas_sin_repetir_y_en_orden(m):
    trozos = [{"fuente": "menu.md"}, {"fuente": "historia.md"}, {"fuente": "menu.md"}, {"fuente": "faq.md"}]
    r = m.fuentes_unicas(trozos)
    assert r == ["menu.md", "historia.md", "faq.md"], (
        f"Esperaba ['menu.md', 'historia.md', 'faq.md'] (sin repetir, en orden de aparición) y obtuve {r!r}."
    )
    assert m.fuentes_unicas([]) == [], "Sin trozos, fuentes_unicas debe devolver []."


def test_c_responde_el_precio_del_cafe_aurora(m):
    q, r = _preguntar(m, "e01")
    respuesta = _normalizar(r["respuesta"])
    assert any(precio in respuesta for precio in ("3.900", "3900", "3,900", "3 900")), (
        f"Pregunta: {q['pregunta']}\nLa respuesta debería incluir el precio $3.900 y fue: {r['respuesta']!r}\n"
        "Revisa que pases los trozos recuperados a responder()."
    )
    assert q["fuente"] in r["fuentes"], f"Entre las fuentes debería estar {q['fuente']!r}; obtuve {r['fuentes']!r}."


def test_d_responde_que_significa_el_error_e47(m):
    q, r = _preguntar(m, "e04")
    assert "caudalimetro" in _normalizar(r["respuesta"]), (
        f"Pregunta: {q['pregunta']}\nLa respuesta debería mencionar el caudalímetro y fue: {r['respuesta']!r}"
    )
    assert q["fuente"] in r["fuentes"], f"Entre las fuentes debería estar {q['fuente']!r}; obtuve {r['fuentes']!r}."


def test_e_responde_el_codigo_de_cliente_del_servicio_tecnico(m):
    q, r = _preguntar(m, "e17")
    assert "2207" in r["respuesta"], (
        f"Pregunta: {q['pregunta']}\nLa respuesta debería incluir el código NB-2207 y fue: {r['respuesta']!r}"
    )
    assert q["fuente"] in r["fuentes"], f"Entre las fuentes debería estar {q['fuente']!r}; obtuve {r['fuentes']!r}."


def test_f_pregunta_fuera_de_dominio_dice_no_lo_encuentro(m):
    q, r = _preguntar(m, "e20")
    assert "no lo encuentro" in _normalizar(r["respuesta"]), (
        f"Pregunta: {q['pregunta']}\nNo está en los documentos, así que la respuesta debería decir "
        f"'No lo encuentro en los documentos.' y fue: {r['respuesta']!r}\nRevisa el paso b (umbral)."
    )
