"""Pruebas del ejercicio 6.3 (usan Ollama y Qdrant de verdad).

Comprueban hechos clave del corpus de Nébula Café, no frases exactas.
"""
import unicodedata

REQUIERE = ["ollama", "qdrant"]

CLAVES = {"pregunta_autonoma", "respuesta", "fuentes", "trozos"}


def _norm(texto: str) -> str:
    texto = unicodedata.normalize("NFD", str(texto).lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def test_sin_historial_responde_directo(m):
    m.preparar_coleccion()
    pregunta = "¿Cuánto cuesta el Café Aurora?"
    r = m.responder_en_conversacion([], pregunta)
    assert isinstance(r, dict) and CLAVES <= set(r), f"Debe devolver un dict con las claves {sorted(CLAVES)}."
    assert r["pregunta_autonoma"] == pregunta, (
        "Sin historial no hay nada que reformular: la pregunta autónoma debe ser la misma pregunta."
    )
    assert len(r["trozos"]) == 4, "Con k=4 (por defecto) debe devolver 4 trozos."
    assert r["fuentes"] == [t["fuente"] for t in r["trozos"]], (
        "'fuentes' debe ser la lista de t['fuente'] de cada trozo, en el mismo orden."
    )
    assert "menu.md" in r["fuentes"], "Para el precio del Café Aurora la búsqueda debería traer menu.md."
    assert "3.900" in r["respuesta"], f"La respuesta debería mencionar $3.900. Respondió: {r['respuesta']!r}"


def test_reformula_una_pregunta_de_seguimiento(m):
    m.preparar_coleccion()
    historial = [
        {"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
        {"role": "assistant", "content": "El Café Aurora cuesta $3.900 [1]."},
    ]
    copia = [dict(x) for x in historial]
    r = m.responder_en_conversacion(historial, "¿Y qué ingredientes lleva?", k=3)
    assert historial == copia, "No modifiques el historial que recibes."
    assert "aurora" in _norm(r["pregunta_autonoma"]), (
        "Con historial, la pregunta autónoma debe nombrar al Café Aurora. "
        f"Obtuviste: {r['pregunta_autonoma']!r}. ¿Estás llamando al LLM con mensajes_reformulacion?"
    )
    assert len(r["trozos"]) == 3, "Respeta el parámetro k (aquí k=3)."
    assert r["fuentes"] and r["fuentes"][0] == "menu.md", (
        "Buscando con la pregunta autónoma, el primer trozo debería venir de menu.md. "
        "¿Buscas con la pregunta autónoma y no con la original?"
    )
    respuesta = _norm(r["respuesta"])
    assert "cardamomo" in respuesta or "ulmo" in respuesta, (
        f"La respuesta debería mencionar los ingredientes del Café Aurora. Respondió: {r['respuesta']!r}"
    )


def test_seguimiento_sobre_la_maquina(m):
    m.preparar_coleccion()
    historial = [
        {"role": "user", "content": "La máquina marca el error E-47, ¿qué significa?"},
        {"role": "assistant", "content": "Es un fallo del caudalímetro del grupo 2: puedes seguir con el grupo 1 [1]."},
    ]
    r = m.responder_en_conversacion(historial, "¿Y a quién tengo que llamar?")
    autonoma = _norm(r["pregunta_autonoma"])
    assert any(x in autonoma for x in ("e-47", "caudalimetro", "maquina", "grupo 2")), (
        "La pregunta autónoma debería incluir el tema del historial (el error E-47 / la máquina). "
        f"Obtuviste: {r['pregunta_autonoma']!r}"
    )
    assert "maquina_vesta_3000.md" in r["fuentes"], (
        "La búsqueda debería traer el manual de la máquina (maquina_vesta_3000.md). "
        f"Pregunta autónoma usada: {r['pregunta_autonoma']!r}"
    )
    respuesta = _norm(r["respuesta"])
    assert "andes" in respuesta or "tecnic" in respuesta, (
        f"La respuesta debería indicar que hay que llamar al servicio técnico. Respondió: {r['respuesta']!r}"
    )
