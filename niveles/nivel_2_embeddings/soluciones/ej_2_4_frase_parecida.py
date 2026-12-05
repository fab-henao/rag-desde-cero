"""Solución de referencia del ejercicio 2.4 · La frase más parecida (con embeddings reales)."""
import numpy as np

from comun import embed


def _coseno(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def ranking(frase: str, candidatas: list[str]) -> list[tuple[str, float]]:
    """Devuelve [(candidata, similitud), ...] ordenado de más a menos parecida a `frase`."""
    if not candidatas:
        raise ValueError("La lista de candidatas está vacía")
    vectores = embed([frase] + list(candidatas))  # una sola llamada: fila 0 = consulta
    consulta, docs = vectores[0], vectores[1:]
    pares = [(texto, _coseno(consulta, v)) for texto, v in zip(candidatas, docs)]
    return sorted(pares, key=lambda t: t[1], reverse=True)


def frase_mas_parecida(frase: str, candidatas: list[str]) -> tuple[str, float]:
    """Devuelve (candidata, similitud) de la candidata más parecida a `frase`."""
    return ranking(frase, candidatas)[0]


if __name__ == "__main__":
    candidatas = [
        "Se admiten perros y gatos con correa o transportín en la terraza.",
        "El wifi es gratuito. La red se llama Nebula-Clientes.",
        "Cada persona tiene 15 días hábiles de vacaciones al año.",
    ]
    for texto, similitud in ranking("Can I bring my dog?", candidatas):
        print(f"{similitud:.3f}  {texto}")
