"""Pruebas del ejercicio 5.3 (umbral de score). No necesitan servicios: los scores vienen dados."""
import copy

REQUIERE = []

AURORA = [
    {"fuente": "menu.md", "seccion": "Bebidas de autor", "texto": "Café Aurora... Precio: $3.900.", "score": 0.710},
    {"fuente": "menu.md", "seccion": "Cafés clásicos", "texto": "Espresso $1.800...", "score": 0.653},
    {"fuente": "menu.md", "seccion": "Leches vegetales y extras", "texto": "Leche de avena... $400 adicionales.", "score": 0.524},
    {"fuente": "historia.md", "seccion": "Fundación", "texto": "Nébula Café fue fundada...", "score": 0.380},
]
FRANCIA = [
    {"fuente": "menu.md", "seccion": "Sin cafeína", "texto": "Chocolate caliente...", "score": 0.327},
    {"fuente": "menu.md", "seccion": "Comida", "texto": "Sándwich Saturno...", "score": 0.319},
    {"fuente": "menu.md", "seccion": "Cafés clásicos", "texto": "Espresso...", "score": 0.316},
]


def test_filtra_y_conserva_el_orden(m):
    r = m.filtrar_por_umbral(AURORA, 0.5)
    assert [t["score"] for t in r] == [0.710, 0.653, 0.524], (
        "Con umbral 0.5 deben quedar los 3 primeros trozos, en el mismo orden en que venían.")
    assert m.filtrar_por_umbral(FRANCIA, 0.40) == [], "Ningún trozo de la pregunta sobre Francia supera 0.40."


def test_score_igual_al_umbral_se_acepta(m):
    r = m.filtrar_por_umbral(AURORA, 0.653)
    assert len(r) == 2, "Un score IGUAL al umbral debe aceptarse (usa >=, no >)."
    assert m.es_fuera_de_dominio(FRANCIA, 0.327) is False, (
        "Si el mejor score es exactamente el umbral, la pregunta NO es fuera de dominio.")


def test_detecta_fuera_de_dominio(m):
    assert m.es_fuera_de_dominio(FRANCIA, 0.40) is True, (
        "El mejor score de 'capital de Francia' es 0.327 < 0.40: debe ser fuera de dominio (True).")
    assert m.es_fuera_de_dominio(AURORA, 0.40) is False, (
        "El mejor score de la pregunta del Café Aurora es 0.710: NO es fuera de dominio.")
    assert m.es_fuera_de_dominio([], 0.40) is True, "Sin resultados no hay nada que responder: debe devolver True."


def test_no_asume_orden_ni_modifica_la_lista(m):
    desordenados = [AURORA[3], AURORA[0], AURORA[2]]  # 0.380, 0.710, 0.524
    copia = copy.deepcopy(desordenados)
    assert m.es_fuera_de_dominio(desordenados, 0.60) is False, (
        "El mejor score (0.710) está en la segunda posición: no asumas que el primero es el mejor.")
    assert [t["score"] for t in m.filtrar_por_umbral(desordenados, 0.5)] == [0.710, 0.524], (
        "Debe conservar el orden original de los que pasan el umbral.")
    assert desordenados == copia, "No modifiques la lista que recibes: devuelve una nueva."
