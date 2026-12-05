"""Ejercicio 5.1 · Métricas de recuperación: hit rate@k, recall@k y MRR.  (SOLUCIÓN DE REFERENCIA)

Las tres funciones reciben lo mismo:
  - rankings:   una lista de rankings, UNO POR PREGUNTA. Cada ranking es la lista de ids de trozos que
                devolvió el buscador, en orden (el primero es el más parecido).
  - relevantes: una lista de conjuntos, UNO POR PREGUNTA, con los ids de los trozos que sí responden.
Y devuelven el PROMEDIO sobre las preguntas (un número entre 0 y 1).

Reglas comunes:
  - Las preguntas con el conjunto de relevantes vacío (fuera de dominio) se IGNORAN: no cuentan ni en la
    suma ni en el divisor.
  - Si no queda ninguna pregunta que contar, devuelve 0.0.

Ejemplo (2 preguntas):
    rankings   = [["t7", "t2", "t9"], ["t1", "t4", "t5"]]
    relevantes = [{"t2"},             {"t8"}]
    hit_rate_at_k(rankings, relevantes, k=1) -> 0.0   (ninguna tiene el relevante en la posición 1)
    hit_rate_at_k(rankings, relevantes, k=2) -> 0.5   (la primera sí, la segunda no)
    mrr(rankings, relevantes)                -> 0.25  ((1/2 + 0) / 2)
"""


def _pares_validos(rankings: list[list[str]], relevantes: list[set[str]]) -> list[tuple[list[str], set[str]]]:
    return [(r, set(rel)) for r, rel in zip(rankings, relevantes) if rel]


def hit_rate_at_k(rankings: list[list[str]], relevantes: list[set[str]], k: int) -> float:
    """Fracción de preguntas con AL MENOS un id relevante entre los k primeros del ranking."""
    pares = _pares_validos(rankings, relevantes)
    if not pares:
        return 0.0
    aciertos = sum(any(id_ in rel for id_ in ranking[:k]) for ranking, rel in pares)
    return aciertos / len(pares)


def recall_at_k(rankings: list[list[str]], relevantes: list[set[str]], k: int) -> float:
    """Promedio de: (relevantes DISTINTOS encontrados en los k primeros) / (total de relevantes)."""
    pares = _pares_validos(rankings, relevantes)
    if not pares:
        return 0.0
    total = sum(len(set(ranking[:k]) & rel) / len(rel) for ranking, rel in pares)
    return total / len(pares)


def mrr(rankings: list[list[str]], relevantes: list[set[str]]) -> float:
    """Mean Reciprocal Rank: promedio de 1/posición del PRIMER relevante (posiciones desde 1; 0 si no aparece)."""
    pares = _pares_validos(rankings, relevantes)
    if not pares:
        return 0.0
    total = 0.0
    for ranking, rel in pares:
        for posicion, id_ in enumerate(ranking, start=1):
            if id_ in rel:
                total += 1 / posicion
                break
    return total / len(pares)
