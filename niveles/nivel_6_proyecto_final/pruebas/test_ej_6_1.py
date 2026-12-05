"""Pruebas del ejercicio 6.1 (no necesitan servicios)."""
REQUIERE = []

HISTORIAL = [
    {"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
    {"role": "assistant", "content": "El Café Aurora cuesta $3.900 [1]."},
]


def _largo(n_turnos: int) -> list[dict]:
    h = []
    for i in range(1, n_turnos + 1):
        h.append({"role": "user", "content": f"pregunta {i}"})
        h.append({"role": "assistant", "content": f"respuesta {i}"})
    return h


def test_sin_historial_devuelve_lista_vacia(m):
    r = m.reformular_pregunta([], "¿Cuánto cuesta el Café Aurora?")
    assert r == [], (
        "Si no hay historial no hay nada que reformular: debe devolver una lista vacía [] "
        f"(devolvió {r!r})."
    )


def test_devuelve_mensaje_system_y_user(m):
    r = m.reformular_pregunta(HISTORIAL, "¿Y qué ingredientes lleva?")
    assert isinstance(r, list) and len(r) == 2, "Debe devolver una lista con exactamente 2 mensajes."
    assert r[0].get("role") == "system" and r[1].get("role") == "user", (
        "El primer mensaje debe tener role 'system' y el segundo role 'user'."
    )
    assert r[0].get("content") == m.SISTEMA_REFORMULAR, "El mensaje system debe usar la constante SISTEMA_REFORMULAR."


def test_formato_exacto_del_mensaje_user(m):
    r = m.reformular_pregunta(HISTORIAL, "¿Y qué ingredientes lleva?")
    esperado = (
        "HISTORIAL:\n"
        "Usuario: ¿Cuánto cuesta el Café Aurora?\n"
        "Asistente: El Café Aurora cuesta $3.900 [1].\n\n"
        "PREGUNTA DE SEGUIMIENTO: ¿Y qué ingredientes lleva?\n\n"
        "PREGUNTA AUTÓNOMA:"
    )
    obtenido = r[1]["content"]
    assert "Usuario: ¿Cuánto cuesta el Café Aurora?" in obtenido, "Cada mensaje del usuario va como 'Usuario: <texto>'."
    assert "Asistente: El Café Aurora cuesta $3.900 [1]." in obtenido, (
        "Cada mensaje del asistente va como 'Asistente: <texto>'."
    )
    assert obtenido == esperado, (
        "El texto no tiene el formato exacto. Revisa los saltos de línea: 'HISTORIAL:\\n' + líneas + "
        f"'\\n\\nPREGUNTA DE SEGUIMIENTO: ...' + '\\n\\nPREGUNTA AUTÓNOMA:'.\nObtuviste:\n{obtenido!r}"
    )


def test_solo_usa_los_ultimos_turnos(m):
    r = m.reformular_pregunta(_largo(5), "¿y eso?")
    texto = r[1]["content"]
    assert "pregunta 5" in texto and "respuesta 5" in texto, "Debe incluir el turno más reciente."
    assert "pregunta 3" in texto, "Con max_turnos=3 (por defecto) debe incluir los turnos 3, 4 y 5."
    assert "pregunta 2" not in texto and "pregunta 1" not in texto, (
        "Con max_turnos=3 no debe incluir turnos más antiguos que los últimos 3 (2 mensajes por turno)."
    )
    r1 = m.reformular_pregunta(_largo(5), "¿y eso?", max_turnos=1)[1]["content"]
    assert "pregunta 5" in r1 and "pregunta 4" not in r1, "Con max_turnos=1 solo debe quedar el último turno."


def test_respeta_el_orden_y_no_modifica_el_historial(m):
    h = _largo(2)
    copia = [dict(x) for x in h]
    texto = m.reformular_pregunta(h, "¿y la otra?")[1]["content"]
    assert texto.index("pregunta 1") < texto.index("respuesta 1") < texto.index("pregunta 2"), (
        "Los mensajes deben aparecer en orden cronológico (lo más antiguo primero)."
    )
    assert texto.index("respuesta 2") < texto.index("¿y la otra?"), "La pregunta de seguimiento va después del historial."
    assert h == copia, "No modifiques la lista de historial que recibes."
