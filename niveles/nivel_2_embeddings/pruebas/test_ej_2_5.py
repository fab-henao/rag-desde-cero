"""Pruebas del ejercicio 2.5 (no necesitan servicios)."""
import numpy as np

REQUIERE = []

EJEMPLO = [[0.9, 0.1, 0.2], [0.8, 0.3, 0.5]]


def test_posicion_del_enunciado(m):
    assert m.posicion_correcta([0.40, 0.90, 0.70], 2) == 2, \
        "En [0.40, 0.90, 0.70] la frase 2 (0.70) queda segunda: solo la 0.90 le gana"
    assert m.posicion_correcta([0.40, 0.90, 0.70], 1) == 1, "La frase con la similitud más alta debe quedar en el puesto 1"
    assert m.posicion_correcta([0.40, 0.90, 0.70], 0) == 3, "La frase con la similitud más baja de 3 queda en el puesto 3"
    assert isinstance(m.posicion_correcta(np.array([0.1, 0.2]), 0), int), "Devuelve un int de Python (usa int(...))"


def test_posicion_con_empate(m):
    assert m.posicion_correcta([0.5, 0.5, 0.2], 1) == 1, \
        "Si otra frase EMPATA con la correcta no le gana: cuenta solo las que son estrictamente mayores"


def test_tasa_top_k_del_enunciado(m):
    assert abs(m.tasa_top_k(EJEMPLO, [0, 1], k=1) - 0.5) < 1e-9, "En el ejemplo, top-1 acierta 1 de 2 preguntas (0.5)"
    assert abs(m.tasa_top_k(EJEMPLO, [0, 1], k=2) - 0.5) < 1e-9, "La correcta de la pregunta 1 está 3.ª: con k=2 sigue fuera"
    assert abs(m.tasa_top_k(EJEMPLO, [0, 1], k=3) - 1.0) < 1e-9, "Con k=3 y solo 3 frases, todas las correctas entran"


def test_tasa_con_matriz_grande(m):
    rng = np.random.default_rng(7)
    sims = rng.uniform(0.2, 0.6, size=(15, 35))
    correctas = list(range(15))
    for i in range(10):          # las 10 primeras preguntas: correcta claramente primera
        sims[i, i] = 0.95
    sims[10, 10] = sims[10].max() + 0.0  # empate con la mejor -> sigue siendo top-1
    t1 = m.tasa_top_k(sims, correctas, k=1)
    t35 = m.tasa_top_k(sims, correctas, k=35)
    assert t1 >= 11 / 15 - 1e-9, "Al menos 11 de 15 preguntas tienen su correcta primera (10 claras + 1 empate)"
    assert abs(t35 - 1.0) < 1e-9, "Con k igual al número de frases, la tasa debe ser 1.0"
    assert isinstance(t1, float), "La tasa debe ser un float de Python entre 0 y 1"


def test_fallos_top1(m):
    assert m.fallos_top1(EJEMPLO, [0, 1]) == [(1, 0, 3)], \
        "En el ejemplo solo falla la pregunta 1: eligió la frase 0 y la correcta quedó 3.ª -> [(1, 0, 3)]"
    assert m.fallos_top1([[0.2, 0.9], [0.7, 0.1]], [1, 0]) == [], "Si todas aciertan, la lista de fallos queda vacía"
