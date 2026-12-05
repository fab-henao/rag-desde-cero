"""Operaciones con vectores. Las implementas tú mismo en el nivel 2."""
import numpy as np


def similitud_coseno(a, b) -> float:
    """cos(θ) = (a·b) / (|a|·|b|). 1 = misma dirección, 0 = sin relación, -1 = opuestos."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        raise ValueError("No se puede calcular el coseno con un vector de longitud 0 (no tiene dirección).")
    return float(np.dot(a, b) / (na * nb))


def normalizar(m: np.ndarray) -> np.ndarray:
    """Divide cada vector (fila) por su longitud para que mida 1."""
    m = np.asarray(m, dtype=np.float32)
    normas = np.linalg.norm(m) if m.ndim == 1 else np.linalg.norm(m, axis=1, keepdims=True)
    if np.any(normas == 0):
        raise ValueError("No se puede normalizar un vector de longitud 0 (no tiene dirección).")
    return m / normas


def matriz_similitud(vectores: np.ndarray) -> np.ndarray:
    """Similitud coseno de todos contra todos."""
    v = normalizar(vectores)
    return v @ v.T


def top_k(consulta: np.ndarray, vectores: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """Índices y similitudes de los k vectores más parecidos a la consulta (búsqueda exacta)."""
    sims = normalizar(vectores) @ normalizar(consulta)
    orden = np.argsort(-sims)[:k]
    return [(int(i), float(sims[i])) for i in orden]
