"""Solución de referencia del ejercicio 2.1 · Norma y similitud coseno a mano."""
import numpy as np


def norma(v) -> float:
    """Devuelve el largo (norma euclidiana) del vector v como float."""
    v = np.asarray(v, dtype=float)
    return float(np.sqrt(np.sum(v ** 2)))


def similitud_coseno(a, b) -> float:
    """Devuelve el coseno del ángulo entre a y b (entre -1 y 1).

    Lanza ValueError si alguno de los vectores tiene norma 0.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = norma(a), norma(b)
    if na == 0 or nb == 0:
        raise ValueError("No se puede calcular el coseno con un vector de norma 0")
    return float(np.dot(a, b) / (na * nb))


if __name__ == "__main__":
    print(norma([3, 4]))
    print(similitud_coseno([1, 2], [2, 1]))
