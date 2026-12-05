"""Pruebas del ejercicio 1.2 (no necesitan servicios)."""
from comun import cargar_documentos

REQUIERE = []


def test_estimar_tokens_casos_basicos(m):
    casos = {"": 0, "hola": 1, "abcd": 1, "abcde": 2, "a" * 400: 100, "a" * 401: 101}
    for texto, esperado in casos.items():
        obtenido = m.estimar_tokens(texto)
        muestra = texto if len(texto) < 10 else f"{len(texto)} letras"
        assert obtenido == esperado, (
            f"estimar_tokens({muestra!r}) debería dar {esperado} y dio {obtenido!r}. "
            "Recuerda: caracteres / 4, redondeando hacia ARRIBA."
        )


def test_estimar_tokens_devuelve_entero(m):
    r = m.estimar_tokens("El Café Aurora cuesta $3.900.")
    assert isinstance(r, int), f"Debe devolver un int (entero), devolvió {type(r).__name__}. ¿Olvidaste redondear?"
    assert r == 8, f"'El Café Aurora cuesta $3.900.' tiene 29 caracteres: 29/4 = 7,25 → 8 tokens. Obtuve {r}."


def test_cabe_en_contexto_en_el_limite_justo(m):
    assert m.cabe_en_contexto(["abcde", "abcde"], 4) is True, (
        "2 + 2 = 4 tokens con límite 4: debe caber (menor O IGUAL)."
    )
    assert m.cabe_en_contexto(["abcde", "abcde"], 3) is False, "4 tokens con límite 3 NO cabe."
    assert m.cabe_en_contexto([], 0) is True, "Una lista vacía ocupa 0 tokens: siempre cabe."


def test_cabe_en_contexto_suma_cada_texto_por_separado(m):
    # Juntos serían 6 caracteres -> 2 tokens, pero por separado son 1 + 1 + 1 = 3 tokens.
    textos = ["ab", "cd", "ef"]
    assert m.cabe_en_contexto(textos, 3) is True, "Con límite 3 debe caber (1 + 1 + 1 = 3)."
    assert m.cabe_en_contexto(textos, 2) is False, (
        "Cada texto se estima POR SEPARADO (cada uno redondea hacia arriba): 1 + 1 + 1 = 3 > 2."
    )


def test_documentos_de_nebula_cafe(m):
    textos = [d["texto"] for d in cargar_documentos()]
    total = sum(m.estimar_tokens(t) for t in textos)
    esperado = sum(-(-len(t) // 4) for t in textos)
    assert total == esperado, f"Los documentos de Nébula Café deberían sumar {esperado} tokens estimados, sumaron {total}."
    assert m.cabe_en_contexto(textos, 4096) is True, f"~{esperado} tokens deberían caber en una ventana de 4096."
    assert m.cabe_en_contexto(textos, 2048) is False, f"~{esperado} tokens NO caben en una ventana de 2048."
