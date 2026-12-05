"""Ejercicio 2.3 · Matriz de similitud de todos contra todos

Cuando tienes muchos textos, compararlos de a pares es lento de escribir. Una
MATRIZ DE SIMILITUD guarda el coseno de todos contra todos: la celda [i, j] es la
similitud entre el vector i y el vector j.

1. matriz_similitud(vectores): recibe una matriz (n, d) (una fila por vector) y devuelve
   una matriz (n, n) con la similitud coseno de cada par.

       vectores = [[1, 0],
                   [1, 1],
                   [0, 2]]
       matriz_similitud(vectores) ->
           [[1.000, 0.707, 0.000],
            [0.707, 1.000, 0.707],
            [0.000, 0.707, 1.000]]

   Propiedades que se deben cumplir: diagonal = 1 y simétrica (S[i, j] == S[j, i]).
   Truco: si normalizas cada FILA (largo 1), el coseno es solo el producto punto,
   y `normalizadas @ normalizadas.T` calcula todos los productos punto de una vez.

2. par_mas_parecido(vectores): devuelve (i, j, similitud) del par de vectores DISTINTOS
   más parecido, con i < j. No vale comparar un vector consigo mismo.

       par_mas_parecido([[1, 0], [0, 1], [2, 0.2]])  ->  (0, 2, 0.995...)
       ([1, 0] y [2, 0.2] apuntan casi hacia el mismo lado)

Reglas: usa numpy, acepta listas o arrays, no modifiques la entrada y no importes nada de `comun`.

Corrige con:  uv run curso ejercicio 2.3
"""
import numpy as np


def matriz_similitud(vectores) -> np.ndarray:
    """Devuelve la matriz (n, n) de similitud coseno entre las filas de `vectores`."""
    raise NotImplementedError("TODO: normaliza cada fila y multiplica la matriz por su transpuesta")


def par_mas_parecido(vectores) -> tuple[int, int, float]:
    """Devuelve (i, j, similitud) del par más parecido con i < j."""
    raise NotImplementedError("TODO: recorre los pares i < j de la matriz de similitud y guarda el mayor")


if __name__ == "__main__":
    # Prueba tus funciones con: uv run python niveles/nivel_2_embeddings/ejercicios/ej_2_3_matriz.py
    ejemplo = [[1, 0], [1, 1], [0, 2]]
    print(np.round(matriz_similitud(ejemplo), 3))
    print(par_mas_parecido([[1, 0], [0, 1], [2, 0.2]]))
