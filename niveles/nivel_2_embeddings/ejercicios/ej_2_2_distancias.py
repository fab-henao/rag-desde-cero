"""Ejercicio 2.2 · Distancia euclidiana, normalizar y la gran equivalencia

En este ejercicio vas a comprobar con tus propias funciones la idea clave del nivel:
con vectores NORMALIZADOS (largo 1), la similitud coseno y el producto punto son lo mismo,
y la distancia euclidiana ordena igual (pero al revés).

1. distancia_euclidiana(a, b): el largo de la flecha que va de la punta de a a la punta de b.

       distancia_euclidiana([0, 0], [3, 4])  ->  5.0
       distancia_euclidiana([1, 1], [1, 1])  ->  0.0

2. normalizar(v): devuelve un NUEVO array que apunta igual que v pero mide 1.
   No modifiques el vector original. Si v mide 0, lanza ValueError.

       normalizar([3, 4])  ->  array([0.6, 0.8])

3. comparar_metricas(a, b): devuelve un diccionario con TRES números (float):

       {
         "coseno": similitud coseno entre a y b (con los vectores originales),
         "punto_normalizados": producto punto entre normalizar(a) y normalizar(b),
         "euclidiana_normalizados": distancia euclidiana entre normalizar(a) y normalizar(b),
       }

       comparar_metricas([1, 0], [0, 1])
       -> {"coseno": 0.0, "punto_normalizados": 0.0, "euclidiana_normalizados": 1.4142...}

   Si lo haces bien, siempre se cumplirá:
       coseno == punto_normalizados
       euclidiana_normalizados ** 2 == 2 - 2 * coseno

Reglas: usa numpy, acepta listas o arrays y no importes nada de `comun`.

Corrige con:  uv run curso ejercicio 2.2
"""
import numpy as np


def distancia_euclidiana(a, b) -> float:
    """Distancia en línea recta entre las puntas de a y b."""
    raise NotImplementedError("TODO: la norma de la resta a - b")


def normalizar(v) -> np.ndarray:
    """Devuelve una copia de v con largo 1. Lanza ValueError si v mide 0."""
    raise NotImplementedError("TODO: divide el vector por su largo")


def comparar_metricas(a, b) -> dict:
    """Devuelve {"coseno", "punto_normalizados", "euclidiana_normalizados"} como floats."""
    raise NotImplementedError("TODO: calcula las tres medidas y devuélvelas en un diccionario")


if __name__ == "__main__":
    # Prueba tus funciones con: uv run python niveles/nivel_2_embeddings/ejercicios/ej_2_2_distancias.py
    print(distancia_euclidiana([0, 0], [3, 4]))
    print(normalizar([3, 4]))
    print(comparar_metricas([1, 2], [2, 1]))
