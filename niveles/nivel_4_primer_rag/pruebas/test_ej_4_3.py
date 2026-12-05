"""Pruebas del ejercicio 4.3 · formatear_contexto, construir_mensajes y extraer_citas."""
REQUIERE = []

TROZOS = [
    {
        "fuente": "menu.md",
        "seccion": "Bebidas de autor",
        "texto": "- **Café Aurora**: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $3.900.",
        "score": 0.71,
    },
    {
        "fuente": "menu.md",
        "seccion": "Leches vegetales y extras",
        "texto": "- Leche de avena, almendra o coco: $400 adicionales.",
        "score": 0.52,
    },
]

ESPERADO = (
    "[1] (fuente: menu.md › Bebidas de autor)\n"
    "- **Café Aurora**: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $3.900.\n"
    "\n"
    "[2] (fuente: menu.md › Leches vegetales y extras)\n"
    "- Leche de avena, almendra o coco: $400 adicionales."
)


def test_formatear_contexto_numera_y_pone_la_fuente(m):
    r = m.formatear_contexto(TROZOS)
    assert isinstance(r, str), "formatear_contexto debe devolver un string."
    assert r.startswith("[1] (fuente: menu.md › Bebidas de autor)\n"), (
        f"El primer bloque debe empezar con '[1] (fuente: menu.md › Bebidas de autor)' y un salto "
        f"de línea. Tu resultado empieza así: {r[:60]!r}"
    )
    assert r == ESPERADO, (
        "El formato no coincide exactamente. Revisa: numeración desde 1, '(fuente: X › Y)', salto de "
        "línea antes del texto, y una línea en blanco entre bloques (sin línea en blanco al final).\n"
        f"Esperado:\n{ESPERADO}\n\nObtuve:\n{r}"
    )


def test_formatear_contexto_sin_seccion_y_lista_vacia(m):
    r = m.formatear_contexto([{"fuente": "nota_turno.txt", "texto": "Recuerda la app Constelación."}])
    assert r == "[1] (fuente: nota_turno.txt)\nRecuerda la app Constelación.", (
        f"Si el trozo no tiene 'seccion', escribe solo '(fuente: nota_turno.txt)'. Obtuve {r!r}."
    )
    r = m.formatear_contexto([{"fuente": "a.md", "seccion": "", "texto": "x"}])
    assert r == "[1] (fuente: a.md)\nx", f"Una 'seccion' vacía se trata igual que si no existiera. Obtuve {r!r}."
    assert m.formatear_contexto([]) == "(sin resultados)", "Con una lista vacía devuelve exactamente '(sin resultados)'."


def test_construir_mensajes_system_y_user(m):
    pregunta = "¿Cuánto cuesta el Café Aurora?"
    msgs = m.construir_mensajes(pregunta, TROZOS)
    assert isinstance(msgs, list) and len(msgs) == 2, "construir_mensajes debe devolver una lista con 2 mensajes."
    assert msgs[0] == {"role": "system", "content": m.SISTEMA}, (
        "El primer mensaje debe ser {'role': 'system', 'content': sistema} (por defecto, SISTEMA)."
    )
    assert msgs[1]["role"] == "user", "El segundo mensaje debe tener role 'user'."
    esperado = f"CONTEXTO:\n{ESPERADO}\n\nPREGUNTA: {pregunta}"
    assert msgs[1]["content"] == esperado, (
        "El contenido del mensaje user debe ser 'CONTEXTO:\\n' + contexto + '\\n\\nPREGUNTA: ' + pregunta.\n"
        f"Obtuve:\n{msgs[1]['content']}"
    )
    otro = m.construir_mensajes(pregunta, TROZOS, sistema="Responde en inglés.")
    assert otro[0]["content"] == "Responde en inglés.", "Si te pasan `sistema`, úsalo en el mensaje system."


def test_extraer_citas_formatos_variados(m):
    casos = {
        "Cuesta $3.900 [2]. Lleva avena [1][2].": [1, 2],
        "Llama al servicio técnico [1, 3].": [1, 3],
        "Ver [3],[1] y también [2,4].": [1, 2, 3, 4],
        "No lo encuentro en los documentos.": [],
        "Una [nota] no es cita, pero [10] sí.": [10],
    }
    for texto, esperado in casos.items():
        r = m.extraer_citas(texto)
        assert r == esperado, f"extraer_citas({texto!r}) debería devolver {esperado} y devolvió {r!r}."
        assert all(isinstance(x, int) for x in r), "Las citas deben ser números enteros (int), no strings."
