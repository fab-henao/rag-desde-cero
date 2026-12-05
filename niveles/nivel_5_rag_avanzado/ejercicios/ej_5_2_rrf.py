"""Ejercicio 5.2 · Reciprocal Rank Fusion (RRF).

La búsqueda híbrida hace dos búsquedas (vectorial y BM25) y tiene que combinar sus rankings. Sus puntajes
no son comparables (coseno entre 0 y 1; BM25 puede valer 7), así que RRF usa solo las POSICIONES:

    puntaje(id) = suma, sobre cada lista donde aparece, de 1 / (constante + posición)

- Las posiciones empiezan en 1 (el primero de cada lista tiene posición 1).
- Un id que aparece en varias listas suma un término por cada lista.
- Devuelve los k mejores como lista de tuplas (id, puntaje), de MAYOR a MENOR puntaje.
- Si dos ids empatan en puntaje, va primero el menor en orden alfabético (así el resultado es determinista).

Ejemplo (el de la teoría, constante 60):
    vectorial = ["T3", "T1", "T7", "T2"]
    bm25      = ["T1", "T9", "T3", "T4"]
    fusion_rrf([vectorial, bm25], k=3)
    -> [("T1", 0.03252...), ("T3", 0.03226...), ("T9", 0.01612...)]

    T1 = 1/(60+2) + 1/(60+1) = 0.016129 + 0.016393 = 0.032522

Corrige con:  uv run curso ejercicio 5.2      ·  ¿Atascado?  uv run curso pista 5.2
"""


def fusion_rrf(listas: list[list[str]], k: int = 4, constante: int = 60) -> list[tuple[str, float]]:
    """Fusiona rankings con RRF y devuelve los k mejores [(id, puntaje), ...]."""
    raise NotImplementedError("TODO: acumula 1/(constante + posición) por id y ordena de mayor a menor")
