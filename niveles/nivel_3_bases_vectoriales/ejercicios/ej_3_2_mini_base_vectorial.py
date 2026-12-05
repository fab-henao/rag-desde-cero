"""Ejercicio 3.2 · Tu clase MiniBaseVectorial

Completa una mini base vectorial en memoria, con numpy. No necesitas Ollama: las pruebas usan
vectores inventados de 2 y 3 dimensiones para que puedas comprobar las cuentas a mano.

Métodos a completar:

- `agregar(textos, vectores)`: guarda cada texto junto a su vector. Se puede llamar varias
  veces (los nuevos se suman a los que ya había). Si la cantidad de textos y de vectores no
  coincide, lanza `ValueError`.
- `__len__()`: cuántos textos hay guardados.
- `buscar(vector, k=3)`: devuelve una lista de tuplas `(texto, similitud)` con los k textos más
  parecidos por **similitud coseno**, de mayor a menor similitud.
    * Si k es mayor que la cantidad guardada, devuelve todos.
    * Si la base está vacía, devuelve `[]`.

Ojo: es similitud COSENO, no producto punto. Un vector muy largo no debe ganar solo por ser largo.

Ejemplo:

    >>> base = MiniBaseVectorial()
    >>> base.agregar(["norte", "este"], [[0, 1], [1, 0]])
    >>> base.agregar(["noreste"], [[1, 1]])
    >>> len(base)
    3
    >>> [(t, round(s, 3)) for t, s in base.buscar([0, 2], k=2)]
    [('norte', 1.0), ('noreste', 0.707)]

Corrige con:  uv run curso ejercicio 3.2
"""
import numpy as np


class MiniBaseVectorial:
    def __init__(self):
        self.textos: list[str] = []
        # Sugerencia: guarda aquí una matriz numpy (n, d) con los vectores YA normalizados.
        self.vectores: np.ndarray | None = None

    def agregar(self, textos: list[str], vectores) -> None:
        """Agrega textos con sus vectores (una fila por texto). ValueError si las cantidades no coinciden."""
        raise NotImplementedError("TODO: valida, normaliza los vectores y añádelos (np.vstack)")

    def __len__(self) -> int:
        """Cantidad de textos guardados."""
        raise NotImplementedError("TODO: devuelve cuántos textos hay")

    def buscar(self, vector, k: int = 3) -> list[tuple[str, float]]:
        """Los k textos más parecidos al vector, como [(texto, similitud_coseno), ...] de mayor a menor."""
        raise NotImplementedError("TODO: normaliza la consulta, multiplica, ordena y devuelve el top-k")
