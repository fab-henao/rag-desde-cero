"""Pruebas del ejercicio 3.1 · Búsqueda por palabras clave (no necesita servicios)."""
REQUIERE = []

# Frases reales de los documentos de Nébula Café
TEXTOS = [
    "Se admiten perros y gatos con correa o transportín en la terraza y en el salón principal de todos los locales.",
    'El wifi es gratuito. La red se llama "Nebula-Clientes" y la clave viene impresa en el ticket de compra.',
    "Todos los locales tienen enchufes en la barra larga junto a la ventana.",
    'Solo para grupos de 6 personas o más, a través de la sección "Reservas" de la app Nébula, con al menos 24 horas de anticipación.',
    "Por cada $1.000 de compra se acumula 1 órbita. Con 50 órbitas se canjea una bebida clásica gratis.",
    "Efectivo, tarjetas de débito y crédito, y pago con el celular. No se aceptan transferencias bancarias ni cheques.",
    "E-47: Fallo del caudalímetro del grupo 2. Puedes seguir trabajando solo con el grupo 1 y debes llamar al servicio técnico.",
]


def _como_lista(resultado):
    return [tuple(par) for par in resultado]


def test_encuentra_la_clave_del_wifi(m):
    r = m.busqueda_por_palabras("¿Dónde está la clave del wifi?", TEXTOS, k=1)
    assert isinstance(r, list), "Debes devolver una lista de tuplas (indice, coincidencias)."
    assert len(r) == 1, f"Con k=1 debes devolver 1 resultado, devolviste {len(r)}."
    assert _como_lista(r) == [(1, 2)], (
        f"Esperaba [(1, 2)]: el texto 1 comparte 'clave' y 'wifi' con la consulta. Obtuve {r}."
    )


def test_ordena_de_mas_a_menos_coincidencias(m):
    r = _como_lista(m.busqueda_por_palabras("enchufes en la barra de los locales para pagar con tarjetas", TEXTOS, k=3))
    assert r and r[0] == (2, 3), (
        f"El primero debería ser (2, 3): el texto 2 comparte 'enchufes', 'barra' y 'locales'. Obtuve {r}."
    )
    assert [c for _, c in r] == sorted([c for _, c in r], reverse=True), (
        f"Los resultados deben ir de MÁS a MENOS coincidencias. Obtuve {r}."
    )


def test_empates_primero_el_indice_menor(m):
    r = _como_lista(m.busqueda_por_palabras("locales", TEXTOS, k=5))
    assert r == [(0, 1), (2, 1)], (
        "Los textos 0 y 2 tienen 1 coincidencia cada uno ('locales'); con empate va primero el índice menor. "
        f"Esperaba [(0, 1), (2, 1)] y obtuve {r}."
    )


def test_respeta_k(m):
    consulta = "enchufes en la barra de los locales para pagar con tarjetas"
    for k in (1, 2):
        r = m.busqueda_por_palabras(consulta, TEXTOS, k=k)
        assert len(r) == k, f"Con k={k} debes devolver {k} resultado(s), devolviste {len(r)}."


def test_no_devuelve_textos_sin_coincidencias(m):
    r = m.busqueda_por_palabras("¿Puedo llevar a mi perro?", TEXTOS, k=3)
    assert list(r) == [], (
        "Ningún texto contiene 'llevar' ni 'perro' (la ficha de mascotas dice 'perros', que es otra palabra), "
        f"así que debes devolver una lista vacía. Obtuve {r}. ¿Estás descartando los textos con 0 coincidencias?"
    )


def test_funciona_con_codigos_exactos(m):
    r = _como_lista(m.busqueda_por_palabras("código E-47 del grupo 2", TEXTOS, k=3))
    assert r == [(6, 3)], (
        f"Esperaba [(6, 3)]: el texto 6 comparte 'e-47', 'grupo' y '2'. Obtuve {r}."
    )
