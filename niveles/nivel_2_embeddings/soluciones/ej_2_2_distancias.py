"""Solución de referencia del ejercicio 2.2 · Distancia euclidiana, normalizar y la gran equivalencia."""
import numpy as np


def distancia_euclidiana(a, b) -> float:
    """Distancia en línea recta entre las puntas de a y b."""
    diferencia = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.sqrt(np.sum(diferencia ** 2)))


def normalizar(v) -> np.ndarray:
    """Devuelve una copia de v con largo 1. Lanza ValueError si v mide 0."""
    v = np.asarray(v, dtype=float)
    largo = np.sqrt(np.sum(v ** 2))
    if largo == 0:
        raise ValueError("No se puede normalizar un vector de largo 0")
    return v / largo  # la división crea un array nuevo: el original no cambia


def comparar_metricas(a, b) -> dict:
    """Devuelve {"coseno", "punto_normalizados", "euclidiana_normalizados"} como floats."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    an, bn = normalizar(a), normalizar(b)
    coseno = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return {
        "coseno": coseno,
        "punto_normalizados": float(np.dot(an, bn)),
        "euclidiana_normalizados": distancia_euclidiana(an, bn),
    }


if __name__ == "__main__":
    print(distancia_euclidiana([0, 0], [3, 4]))
    print(normalizar([3, 4]))
    print(comparar_metricas([1, 2], [2, 1]))
