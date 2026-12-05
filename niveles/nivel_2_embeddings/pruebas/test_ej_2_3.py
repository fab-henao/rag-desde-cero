"""Pruebas del ejercicio 2.3 (no necesitan servicios)."""
import numpy as np

REQUIERE = []

EJEMPLO = [[1, 0], [1, 1], [0, 2]]
ESPERADO = np.array([
    [1.0, 1 / np.sqrt(2), 0.0],
    [1 / np.sqrt(2), 1.0, 1 / np.sqrt(2)],
    [0.0, 1 / np.sqrt(2), 1.0],
])


def test_matriz_del_ejemplo(m):
    s = np.asarray(m.matriz_similitud(EJEMPLO), dtype=float)
    assert s.shape == (3, 3), f"Con 3 vectores la matriz debe ser 3x3 y obtuve forma {s.shape}"
    assert np.allclose(s, ESPERADO, atol=1e-6), \
        "Los valores no coinciden con el ejemplo del enunciado: ¿normalizaste cada FILA antes de multiplicar?"


def test_diagonal_uno_y_simetrica(m):
    rng = np.random.default_rng(5)
    vectores = rng.normal(size=(6, 1024)) * rng.uniform(0.5, 5, size=(6, 1))  # filas de largos distintos
    s = np.asarray(m.matriz_similitud(vectores), dtype=float)
    assert s.shape == (6, 6), "Con 6 vectores la matriz debe ser 6x6 (una fila y una columna por vector)"
    assert np.allclose(np.diag(s), 1.0, atol=1e-6), \
        "La diagonal debe valer 1: cada vector es idéntico a sí mismo. ¿Normalizaste por filas (axis=1)?"
    assert np.allclose(s, s.T, atol=1e-6), "La matriz debe ser simétrica: la similitud de A con B es la misma que de B con A"
    i, j = 2, 4
    esperado = np.dot(vectores[i], vectores[j]) / (np.linalg.norm(vectores[i]) * np.linalg.norm(vectores[j]))
    assert abs(s[i, j] - esperado) < 1e-6, "La celda [2, 4] no es la similitud coseno entre los vectores 2 y 4"


def test_no_modifica_la_entrada(m):
    entrada = np.array([[3.0, 4.0], [1.0, 0.0]])
    copia = entrada.copy()
    m.matriz_similitud(entrada)
    assert np.array_equal(entrada, copia), "matriz_similitud no debe modificar la matriz que recibe (evita /= sobre la entrada)"


def test_par_mas_parecido(m):
    i, j, s = m.par_mas_parecido([[1, 0], [0, 1], [2, 0.2]])
    assert (i, j) == (0, 2), f"En el ejemplo del enunciado el par más parecido es (0, 2) y obtuve ({i}, {j})"
    assert abs(s - 2 / np.sqrt(4.04)) < 1e-6, "La similitud del par (0, 2) debería ser 0.995 (2 / raíz de 4.04)"
    vectores = [[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0], [0, 0, 1]]
    i, j, s = m.par_mas_parecido(vectores)
    assert (i, j) == (0, 2), \
        "Con [[1,0,0],[0,1,0],[0.9,0.1,0],[0,0,1]] el par más parecido es (0, 2). ¿Estás excluyendo la diagonal?"
    assert isinstance(s, float), "La similitud debe ser un float de Python (usa float(...))"
