"""Pruebas del ejercicio 5.2 (Reciprocal Rank Fusion). No necesitan servicios."""
REQUIERE = []

VECTORIAL = ["T3", "T1", "T7", "T2"]
BM25 = ["T1", "T9", "T3", "T4"]


def _cerca(a, b, tol=1e-9):
    return abs(a - b) <= tol


def test_ejemplo_de_la_teoria(m):
    r = m.fusion_rrf([VECTORIAL, BM25], k=3)
    assert isinstance(r, list) and all(isinstance(x, tuple) and len(x) == 2 for x in r), (
        "Debe devolver una lista de tuplas (id, puntaje).")
    ids = [id_ for id_, _ in r]
    assert ids == ["T1", "T3", "T9"], (
        f"Con el ejemplo de la teoría el orden debería ser T1, T3, T9 y obtuve {ids}. "
        "T1 está 2.º en una lista y 1.º en la otra: debe ganar.")
    assert _cerca(r[0][1], 1 / 62 + 1 / 61), (
        f"El puntaje de T1 debería ser 1/62 + 1/61 ≈ 0.032522 y obtuve {r[0][1]}. ¿Las posiciones empiezan en 1?")


def test_respeta_k_y_ordena_de_mayor_a_menor(m):
    r = m.fusion_rrf([VECTORIAL, BM25], k=5)
    assert len(r) == 5, f"Con k=5 deben salir 5 resultados y salieron {len(r)}."
    puntajes = [p for _, p in r]
    assert puntajes == sorted(puntajes, reverse=True), "Los resultados deben ir de mayor a menor puntaje."
    assert len(m.fusion_rrf([VECTORIAL, BM25], k=20)) == 6, (
        "Si k es mayor que la cantidad de ids distintos, devuelve todos (aquí hay 6 ids distintos).")


def test_empates_por_orden_alfabetico(m):
    r = m.fusion_rrf([["B", "A"], ["A", "B"]], k=2)
    assert [id_ for id_, _ in r] == ["A", "B"], (
        "A y B tienen exactamente el mismo puntaje (1/61 + 1/62): en un empate va primero el menor alfabéticamente.")
    r2 = m.fusion_rrf([VECTORIAL, BM25], k=6)
    assert [id_ for id_, _ in r2][-2:] == ["T2", "T4"], (
        "T2 y T4 empatan (los dos solo aparecen en la posición 4 de una lista): deben ir en orden T2, T4.")


def test_la_constante_cambia_los_puntajes(m):
    r = m.fusion_rrf([["X", "Y"]], k=2, constante=0)
    assert _cerca(r[0][1], 1.0) and _cerca(r[1][1], 0.5), (
        "Con constante=0, el 1.º vale 1/1 = 1.0 y el 2.º vale 1/2 = 0.5. ¿Estás usando el parámetro `constante`?")


def test_tres_listas_y_ids_reales(m):
    vec = ["maquina_vesta_3000.md::Servicio técnico::0", "maquina_vesta_3000.md::Códigos de error::1"]
    bm25 = ["maquina_vesta_3000.md::Códigos de error::1", "maquina_vesta_3000.md::Servicio técnico::0"]
    multi = ["maquina_vesta_3000.md::Servicio técnico::0", "menu.md::Comida::0"]
    r = m.fusion_rrf([vec, bm25, multi], k=2)
    assert r[0][0] == "maquina_vesta_3000.md::Servicio técnico::0", (
        "El trozo de 'Servicio técnico' aparece en las 3 listas (posiciones 1, 2 y 1): debería quedar primero.")
    assert _cerca(r[0][1], 1 / 61 + 1 / 62 + 1 / 61), "Su puntaje debe sumar un término por cada lista donde aparece."
