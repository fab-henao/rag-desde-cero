"""Ejercicio 5.1 · Métricas de recuperación: hit rate@k, recall@k y MRR.

Vas a programar las métricas que usan los equipos profesionales para saber si su buscador funciona.

Las tres funciones reciben lo mismo:
  - rankings:   una lista de rankings, UNO POR PREGUNTA. Cada ranking es la lista de ids de trozos que
                devolvió el buscador, en orden (el primero es el más parecido).
  - relevantes: una lista de conjuntos, UNO POR PREGUNTA, con los ids de los trozos que sí responden.
Y devuelven el PROMEDIO sobre las preguntas (un número entre 0 y 1).

Reglas comunes:
  - Las preguntas con el conjunto de relevantes vacío (fuera de dominio, como "¿Cuál es la capital de
    Francia?") se IGNORAN: no cuentan ni en la suma ni en el divisor.
  - Si no queda ninguna pregunta que contar, devuelve 0.0.

Ejemplo (2 preguntas):
    rankings   = [["t7", "t2", "t9"], ["t1", "t4", "t5"]]
    relevantes = [{"t2"},             {"t8"}]
    hit_rate_at_k(rankings, relevantes, k=1) -> 0.0   (ninguna tiene el relevante en la posición 1)
    hit_rate_at_k(rankings, relevantes, k=2) -> 0.5   (la primera sí, la segunda no)
    mrr(rankings, relevantes)                -> 0.25  ((1/2 + 0) / 2)

Recall con más de un relevante (por el solapamiento, un dato puede quedar en dos trozos vecinos):
    recall_at_k([["a", "b", "c"]], [{"a", "c"}], k=2) -> 0.5   (encontró "a" pero no "c" en los 2 primeros)

Corrige con:  uv run curso ejercicio 5.1      ·  ¿Atascado?  uv run curso pista 5.1
"""


def hit_rate_at_k(rankings: list[list[str]], relevantes: list[set[str]], k: int) -> float:
    """Fracción de preguntas con AL MENOS un id relevante entre los k primeros del ranking."""
    raise NotImplementedError("TODO: recorre las preguntas, mira ranking[:k] y promedia los aciertos")


def recall_at_k(rankings: list[list[str]], relevantes: list[set[str]], k: int) -> float:
    """Promedio de: (relevantes DISTINTOS encontrados en los k primeros) / (total de relevantes)."""
    raise NotImplementedError("TODO: para cada pregunta, cuántos relevantes hay en ranking[:k] / len(relevantes)")


def mrr(rankings: list[list[str]], relevantes: list[set[str]]) -> float:
    """Mean Reciprocal Rank: promedio de 1/posición del PRIMER relevante (posiciones desde 1; 0 si no aparece)."""
    raise NotImplementedError("TODO: busca la posición del primer relevante y suma 1/posición")
