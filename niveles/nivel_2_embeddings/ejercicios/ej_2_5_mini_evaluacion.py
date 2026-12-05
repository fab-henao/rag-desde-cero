"""Ejercicio 2.5 · Mini evaluación: ¿la frase correcta quedó primera?

Para saber si un modelo de embeddings "busca bien" no basta con mirar un ejemplo.
Se arma un mini set de preguntas, cada una con la frase que la responde, y se cuenta
cuántas veces esa frase queda PRIMERA (top-1) o entre las 3 PRIMERAS (top-3).

La entrada es una matriz de similitudes `sims` de forma (n_preguntas, n_frases):
la celda [i, j] es la similitud coseno entre la pregunta i y la frase j.
`correctas[i]` es el índice de la frase que responde la pregunta i.

1. posicion_correcta(similitudes, indice_correcto): recibe UNA fila (las similitudes de una
   pregunta con todas las frases) y devuelve en qué puesto quedó la frase correcta
   (1 = primera, 2 = segunda...). El puesto es 1 + cuántas frases tienen similitud
   ESTRICTAMENTE mayor que la correcta.

       posicion_correcta([0.40, 0.90, 0.70], indice_correcto=2)  ->  2
       (la 0.90 le gana; la 0.40 no)

2. tasa_top_k(sims, correctas, k): fracción (entre 0 y 1) de preguntas cuya frase correcta
   quedó en el puesto k o mejor.

       sims = [[0.9, 0.1, 0.2],     # pregunta 0: la correcta (0) queda 1.ª
               [0.8, 0.3, 0.5]]     # pregunta 1: la correcta (1) queda 3.ª
       tasa_top_k(sims, [0, 1], k=1) -> 0.5
       tasa_top_k(sims, [0, 1], k=3) -> 1.0

3. fallos_top1(sims, correctas): lista de tuplas (i_pregunta, i_elegida, puesto_correcta)
   de las preguntas donde la frase con más similitud NO era la correcta.
   Con el ejemplo anterior: [(1, 0, 3)]  (la pregunta 1 eligió la frase 0 y la correcta quedó 3.ª)

Reglas: usa numpy, acepta listas o arrays y no importes nada de `comun`.
Esto es una versión pequeña del "hit@k" que formalizarás en el nivel 5.

Corrige con:  uv run curso ejercicio 2.5
"""
import numpy as np


def posicion_correcta(similitudes, indice_correcto: int) -> int:
    """Puesto (1 = primero) de la frase correcta dentro de una fila de similitudes."""
    raise NotImplementedError("TODO: cuenta cuántas similitudes son estrictamente mayores que la de la correcta y suma 1")


def tasa_top_k(sims, correctas: list[int], k: int) -> float:
    """Fracción de preguntas cuya frase correcta quedó entre las k primeras."""
    raise NotImplementedError("TODO: usa posicion_correcta en cada fila y cuenta cuántas quedan en el puesto k o mejor")


def fallos_top1(sims, correctas: list[int]) -> list[tuple[int, int, int]]:
    """(i_pregunta, i_elegida, puesto_correcta) de cada pregunta mal resuelta en el puesto 1."""
    raise NotImplementedError("TODO: para cada fila, compara np.argmax con la correcta y guarda los fallos")


if __name__ == "__main__":
    # Prueba tus funciones con: uv run python niveles/nivel_2_embeddings/ejercicios/ej_2_5_mini_evaluacion.py
    ejemplo = [[0.9, 0.1, 0.2], [0.8, 0.3, 0.5]]
    print(posicion_correcta([0.40, 0.90, 0.70], 2))
    print(tasa_top_k(ejemplo, [0, 1], k=1), tasa_top_k(ejemplo, [0, 1], k=3))
    print(fallos_top1(ejemplo, [0, 1]))
