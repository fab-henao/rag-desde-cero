"""Ejercicio 4.2 · Trocear por párrafos (agrupando hasta un tamaño máximo).

En la lección 2 viste que cortar por párrafos respeta las ideas, pero deja trozos
minúsculos (títulos sueltos) y otros enormes. La solución: **agrupar** párrafos
consecutivos hasta un tamaño máximo, y cortar solo los párrafos que no caben ni solos.

Reglas:

1. Si `tamano_max <= 0`, lanza `ValueError`.
2. Un párrafo es un bloque de texto separado por una o más líneas en blanco
   (una línea en blanco puede tener espacios). Quita los espacios del inicio y
   del final de cada párrafo y descarta los vacíos. Pista: `re.split(r"\\n\\s*\\n", texto)`.
3. Recorre los párrafos en orden y ve armando un trozo:
   - si el trozo actual está vacío, el párrafo pasa a ser el trozo actual;
   - si el párrafo cabe, se agrega al trozo actual separado por "\\n\\n"
     (cabe si `len(actual) + 2 + len(parrafo) <= tamano_max`);
   - si no cabe, cierras el trozo actual (lo agregas a la lista) y el párrafo
     empieza un trozo nuevo.
4. Si un párrafo **solo** ya mide más que `tamano_max`: cierra el trozo actual (si
   hay uno), corta ese párrafo con `cortar_en_palabras(parrafo, tamano_max)` (ya
   está hecha) y agrega **cada pedazo como un trozo propio**. Después sigues con
   un trozo actual vacío.
5. Al terminar, no olvides agregar el último trozo. Texto vacío -> `[]`.

Ejemplo:

    >>> texto = "Primer párrafo.\\n\\nSegundo párrafo.\\n\\n\\nTercero, un poco más largo."
    >>> trocear_por_parrafos(texto, tamano_max=40)
    ['Primer párrafo.\\n\\nSegundo párrafo.', 'Tercero, un poco más largo.']

("Primer párrafo." mide 15 y "Segundo párrafo." 16: 15 + 2 + 16 = 33 <= 40, se
juntan. Agregar el tercero (27) daría 33 + 2 + 27 = 62 > 40, así que empieza otro.)

Prueba tu solución con:  uv run curso ejercicio 4.2
"""
import re  # noqa: F401  (te servirá para separar los párrafos)
import textwrap


def cortar_en_palabras(parrafo: str, tamano_max: int) -> list[str]:
    """(Ya hecha) Corta un párrafo largo en pedazos de <= tamano_max caracteres sin partir palabras.

    >>> cortar_en_palabras("uno dos tres cuatro", 9)
    ['uno dos', 'tres', 'cuatro']
    """
    return textwrap.wrap(parrafo, width=tamano_max, break_long_words=False, break_on_hyphens=False)


def trocear_por_parrafos(texto: str, tamano_max: int) -> list[str]:
    """Agrupa párrafos consecutivos en trozos de como máximo `tamano_max` caracteres.

    Args:
        texto: el texto a trocear (por ejemplo, un documento Markdown).
        tamano_max: largo máximo de cada trozo, en caracteres.

    Returns:
        Lista de trozos. Dentro de un trozo, los párrafos van separados por "\\n\\n".
    """
    raise NotImplementedError("TODO: separa en párrafos y agrúpalos siguiendo las reglas 1-5")


if __name__ == "__main__":
    ejemplo = "Primer párrafo.\n\nSegundo párrafo.\n\n\nTercero, un poco más largo."
    print(trocear_por_parrafos(ejemplo, tamano_max=40))
