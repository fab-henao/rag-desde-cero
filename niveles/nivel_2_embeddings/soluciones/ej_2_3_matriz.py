"""Solución de referencia del ejercicio 2.3 · Matriz de similitud de todos contra todos."""
import numpy as np


def matriz_similitud(vectores) -> np.ndarray:
    """Devuelve la matriz (n, n) de similitud coseno entre las filas de `vectores`."""
    m = np.asarray(vectores, dtype=float)
    largos = np.linalg.norm(m, axis=1, keepdims=True)  # una columna con el largo de cada fila
    normalizadas = m / largos                            # crea una matriz nueva: no toca la entrada
    return normalizadas @ normalizadas.T


def par_mas_parecido(vectores) -> tuple[int, int, float]:
    """Devuelve (i, j, similitud) del par más parecido con i < j."""
    s = matriz_similitud(vectores)
    n = s.shape[0]
    mejor = (0, 1, float("-inf"))
    for i in range(n):
        for j in range(i + 1, n):
            if s[i, j] > mejor[2]:
                mejor = (i, j, float(s[i, j]))
    return mejor


if __name__ == "__main__":
    ejemplo = [[1, 0], [1, 1], [0, 2]]
    print(np.round(matriz_similitud(ejemplo), 3))
    print(par_mas_parecido([[1, 0], [0, 1], [2, 0.2]]))
