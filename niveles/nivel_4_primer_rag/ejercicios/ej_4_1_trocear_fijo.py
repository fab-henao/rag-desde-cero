"""Ejercicio 4.1 · Trocear por tamaño fijo SIN partir palabras (con solapamiento).

En la lección 2 viste que cortar "cada N caracteres" parte palabras por la mitad
("...si el error persist|e, revisa..."). Ahora vas a escribir un troceador de
tamaño fijo que **trabaja con palabras completas** y que además sabe **solapar**.

Reglas (léelas con calma, las pruebas las revisan todas):

1. Validación: si `tamano <= 0`, o si `solapamiento < 0`, o si
   `solapamiento >= tamano`, lanza `ValueError`.
2. Separa el texto en palabras con `texto.split()` (así los saltos de línea y los
   espacios repetidos desaparecen). Cada trozo es un grupo de palabras
   consecutivas unidas con UN espacio. Texto vacío o solo espacios -> `[]`.
3. Llena cada trozo con palabras mientras el largo (en caracteres, contando los
   espacios) sea <= `tamano`. Cuando la siguiente palabra ya no cabe, el trozo
   se cierra.
4. Solapamiento: el trozo siguiente empieza con las ÚLTIMAS palabras del trozo
   que se acaba de cerrar, tomando todas las que quepan en `solapamiento`
   caracteres (contando los espacios entre ellas), pero **nunca el trozo
   entero** (su primera palabra jamás se repite). Si con esa cola la palabra
   nueva no cabe en `tamano`, quita palabras del inicio de la cola hasta que
   quepa (o hasta que la cola quede vacía).
5. Una palabra más larga que `tamano` va sola en su propio trozo (es la única
   excepción a la regla de tamaño; así nunca partimos una palabra).

Ejemplos:

    >>> trocear_fijo("uno dos tres cuatro cinco seis", tamano=10, solapamiento=0)
    ['uno dos', 'tres', 'cuatro', 'cinco seis']
    >>> trocear_fijo("uno dos tres cuatro cinco seis", tamano=10, solapamiento=4)
    ['uno dos', 'dos tres', 'cuatro', 'cinco seis']

En el segundo ejemplo: al cerrar "uno dos", la cola es "dos" (3 <= 4), y
"dos tres" cabe en 10. Al cerrar "dos tres", la cola sería "tres" (4 <= 4), pero
"tres cuatro" mide 11 > 10, así que se quita la cola y el trozo empieza en "cuatro".

Prueba tu solución con:  uv run curso ejercicio 4.1
"""


def _largo(palabras: list[str]) -> int:
    """(Ya hecha) Largo del texto que se obtiene al unir las palabras con un espacio.

    >>> _largo(["uno", "dos"])
    7
    """
    return len(" ".join(palabras))


def trocear_fijo(texto: str, tamano: int, solapamiento: int = 0) -> list[str]:
    """Divide `texto` en trozos de como máximo `tamano` caracteres sin partir palabras.

    Args:
        texto: el texto a trocear.
        tamano: largo máximo de cada trozo, en caracteres.
        solapamiento: cuántos caracteres (como máximo) del final de un trozo se
            repiten al inicio del siguiente, siempre en palabras completas.

    Returns:
        Lista de trozos (strings) en el orden del texto.
    """
    raise NotImplementedError("TODO: implementa trocear_fijo siguiendo las 5 reglas del enunciado")


if __name__ == "__main__":
    print(trocear_fijo("uno dos tres cuatro cinco seis", tamano=10, solapamiento=4))
