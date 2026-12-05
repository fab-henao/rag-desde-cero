"""Pruebas del ejercicio 1.1 (no necesitan servicios)."""
REQUIERE = []

PREGUNTA = "¿Cuánto cuesta el Café Aurora?"
CONTEXTO = "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $3.900."
SISTEMA = "Eres el asistente de Nébula Café. Responde solo con el contexto."


def test_solo_pregunta_da_un_mensaje_de_usuario(m):
    r = m.construir_mensajes(PREGUNTA)
    assert isinstance(r, list), f"Debe devolver una lista, devolvió {type(r).__name__}."
    assert len(r) == 1, f"Sin sistema ni contexto debe haber 1 mensaje, hay {len(r)}."
    assert r[0] == {"role": "user", "content": PREGUNTA}, (
        "Sin contexto, el único mensaje debe ser {'role': 'user', 'content': pregunta}. "
        f"Obtuve: {r[0]!r}"
    )


def test_sistema_va_primero(m):
    r = m.construir_mensajes(PREGUNTA, sistema=SISTEMA)
    assert len(r) == 2, f"Con sistema debe haber 2 mensajes, hay {len(r)}."
    assert r[0].get("role") == "system", "El mensaje de sistema debe ir PRIMERO, con role 'system'."
    assert r[0].get("content") == SISTEMA, "El contenido del mensaje de sistema debe ser el texto de `sistema` tal cual."
    assert r[1].get("role") == "user", "El segundo mensaje debe ser del usuario (role 'user')."


def test_contexto_y_pregunta_en_el_formato_exacto(m):
    r = m.construir_mensajes(PREGUNTA, contexto=CONTEXTO, sistema=SISTEMA)
    esperado = f"CONTEXTO:\n{CONTEXTO}\n\nPREGUNTA: {PREGUNTA}"
    contenido = r[-1].get("content", "")
    assert r[-1].get("role") == "user", "El último mensaje debe ser del usuario."
    assert CONTEXTO in contenido and PREGUNTA in contenido, "El mensaje de usuario debe incluir el contexto Y la pregunta."
    assert contenido.index(CONTEXTO) < contenido.index(PREGUNTA), "El contexto va ANTES que la pregunta."
    assert contenido == esperado, (
        "El formato no es exacto. Debe ser 'CONTEXTO:' + salto de línea + contexto + "
        f"línea en blanco + 'PREGUNTA: ' + pregunta.\nEsperado: {esperado!r}\nObtuve:   {contenido!r}"
    )


def test_sistema_o_contexto_vacios_se_ignoran(m):
    r = m.construir_mensajes(PREGUNTA, contexto="", sistema="   ")
    assert len(r) == 1, "Si `sistema` está vacío o solo tiene espacios, NO se agrega mensaje de sistema."
    assert r[0]["content"] == PREGUNTA, "Si `contexto` está vacío, el mensaje de usuario es solo la pregunta."
    r = m.construir_mensajes(PREGUNTA, contexto=None, sistema=None)
    assert len(r) == 1 and r[0]["role"] == "user", "Con sistema=None y contexto=None debe haber solo el mensaje de usuario."


def test_cada_mensaje_tiene_solo_role_y_content(m):
    r = m.construir_mensajes(PREGUNTA, contexto=CONTEXTO, sistema=SISTEMA)
    for mensaje in r:
        assert isinstance(mensaje, dict), "Cada mensaje debe ser un diccionario."
        assert set(mensaje) == {"role", "content"}, (
            f"Cada mensaje debe tener exactamente las claves 'role' y 'content' (en inglés). Obtuve: {sorted(mensaje)}"
        )
