"""Solución de referencia · Ejercicio 2.5 (mini evaluación top-1 / top-3)."""
import numpy as np


def posicion_correcta(similitudes, indice_correcto: int) -> int:
    """Puesto (1 = primero) de la frase correcta dentro de una fila de similitudes."""
    fila = np.asarray(similitudes, dtype=float)
    return int(np.sum(fila > fila[indice_correcto])) + 1


def tasa_top_k(sims, correctas: list[int], k: int) -> float:
    """Fracción de preguntas cuya frase correcta quedó entre las k primeras."""
    sims = np.asarray(sims, dtype=float)
    if len(correctas) != sims.shape[0]:
        raise ValueError("Debe haber un índice correcto por pregunta (una fila por pregunta)")
    aciertos = sum(posicion_correcta(fila, c) <= k for fila, c in zip(sims, correctas))
    return float(aciertos / len(correctas))


def fallos_top1(sims, correctas: list[int]) -> list[tuple[int, int, int]]:
    """(i_pregunta, i_elegida, puesto_correcta) de cada pregunta mal resuelta en el puesto 1."""
    sims = np.asarray(sims, dtype=float)
    fallos = []
    for i, (fila, c) in enumerate(zip(sims, correctas)):
        elegida = int(np.argmax(fila))
        if elegida != c:
            fallos.append((i, elegida, posicion_correcta(fila, c)))
    return fallos


if __name__ == "__main__":
    ejemplo = [[0.9, 0.1, 0.2], [0.8, 0.3, 0.5]]
    print(posicion_correcta([0.40, 0.90, 0.70], 2))
    print(tasa_top_k(ejemplo, [0, 1], k=1), tasa_top_k(ejemplo, [0, 1], k=3))
    print(fallos_top1(ejemplo, [0, 1]))
