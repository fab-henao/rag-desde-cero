"""Ejercicio 2.1 · Norma y similitud coseno a mano

Vas a escribir las dos funciones más importantes del nivel. Más adelante, toda búsqueda
semántica se reduce a esto.

1. norma(v): el largo de un vector.
   Es Pitágoras con muchas dimensiones: la raíz cuadrada de la suma de las componentes al cuadrado.

       norma([3, 4])      ->  5.0
       norma([1, 2, 2])   ->  3.0

2. similitud_coseno(a, b): el coseno del ángulo entre dos vectores.

       cos = (a · b) / (|a| · |b|)

       similitud_coseno([1, 2], [2, 4])   ->  1.0   (misma dirección)
       similitud_coseno([1, 0], [0, 1])   ->  0.0   (perpendiculares)
       similitud_coseno([1, 2], [2, 1])   ->  0.8   (a·b = 4, |a|·|b| = 5)

   Si alguno de los dos vectores mide 0 (por ejemplo [0, 0]), no se puede dividir:
   lanza ValueError con un mensaje claro.

Reglas:
- Usa numpy (np.dot, np.sqrt, np.sum...). Las funciones deben aceptar listas o arrays.
- Devuelve siempre un float de Python (usa float(...) al final).
- No importes nada de `comun` (¡la idea es que lo construyas tú!).

Corrige con:  uv run curso ejercicio 2.1
"""
import numpy as np


def norma(v) -> float:
    """Devuelve el largo (norma euclidiana) del vector v como float."""
    raise NotImplementedError("TODO: calcula la raíz cuadrada de la suma de los cuadrados")


def similitud_coseno(a, b) -> float:
    """Devuelve el coseno del ángulo entre a y b (entre -1 y 1).

    Lanza ValueError si alguno de los vectores tiene norma 0.
    """
    raise NotImplementedError("TODO: producto punto dividido por el producto de las normas")


if __name__ == "__main__":
    # Puedes probar tus funciones aquí con: uv run python niveles/nivel_2_embeddings/ejercicios/ej_2_1_similitud.py
    print(norma([3, 4]))
    print(similitud_coseno([1, 2], [2, 1]))
