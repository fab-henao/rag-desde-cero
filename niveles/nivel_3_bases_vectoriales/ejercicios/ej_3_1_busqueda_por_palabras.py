"""Ejercicio 3.1 · Búsqueda por palabras clave

Vas a programar el buscador "clásico": ordena textos según cuántas palabras comparten con la
consulta. Así verás con tus propios ojos dónde acierta y dónde falla (comparado con la búsqueda
semántica de la lección 1).

Completa `busqueda_por_palabras(consulta, textos, k)`:

- Usa la función `palabras(texto)` (ya está hecha) para obtener el conjunto de palabras de la
  consulta y de cada texto.
- El puntaje de un texto = cuántas palabras tiene en común con la consulta.
- Devuelve una lista de tuplas `(indice, coincidencias)`:
    * ordenada de MÁS a MENOS coincidencias,
    * si hay empate, primero el de índice MENOR,
    * SIN los textos que tienen 0 coincidencias,
    * como máximo `k` elementos.

Ejemplo:

    >>> textos = ["El wifi es gratuito", "La clave del wifi viene en el ticket", "Hay enchufes"]
    >>> busqueda_por_palabras("clave del wifi", textos, k=2)
    [(1, 2), (0, 1)]

    (el texto 1 comparte "clave" y "wifi"; el texto 0 solo "wifi"; el 2 no comparte nada)

Corrige con:  uv run curso ejercicio 3.1
"""
import re
import unicodedata

PALABRAS_VACIAS = {
    "a", "al", "con", "de", "del", "el", "en", "es", "la", "las", "lo", "los", "mi", "o", "para",
    "por", "que", "se", "su", "un", "una", "y", "hay", "puedo", "cual", "como", "donde", "cuanto", "cuantos",
}


def palabras(texto: str) -> set[str]:
    """(YA HECHA) Conjunto de palabras en minúsculas, sin tildes y sin palabras vacías.

    >>> sorted(palabras("¿Dónde está la CLAVE del wifi?"))
    ['clave', 'esta', 'wifi']
    """
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", texto)) - PALABRAS_VACIAS


def busqueda_por_palabras(consulta: str, textos: list[str], k: int = 3) -> list[tuple[int, int]]:
    """Devuelve hasta k pares (indice, coincidencias), de más a menos coincidencias.

    Empates: primero el índice menor. Los textos con 0 coincidencias no se devuelven.
    """
    raise NotImplementedError("TODO: compara palabras(consulta) con palabras(texto) y arma el top-k")
