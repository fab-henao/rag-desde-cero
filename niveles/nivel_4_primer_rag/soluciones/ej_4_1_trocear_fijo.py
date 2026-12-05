"""Ejercicio 4.1 · Trocear por tamaño fijo SIN partir palabras (con solapamiento).

Solución de referencia.
"""


def _largo(palabras: list[str]) -> int:
    """Largo del texto que se obtiene al unir las palabras con un espacio."""
    return len(" ".join(palabras))


def trocear_fijo(texto: str, tamano: int, solapamiento: int = 0) -> list[str]:
    if tamano <= 0:
        raise ValueError("tamano debe ser mayor que 0")
    if solapamiento < 0 or solapamiento >= tamano:
        raise ValueError("solapamiento debe cumplir 0 <= solapamiento < tamano")

    trozos: list[str] = []
    actual: list[str] = []
    for palabra in texto.split():
        if not actual or _largo(actual + [palabra]) <= tamano:
            actual.append(palabra)
            continue
        # El trozo está lleno: lo cerramos.
        trozos.append(" ".join(actual))
        # Cola de solapamiento: últimas palabras (nunca el trozo entero) que quepan en `solapamiento`.
        cola: list[str] = []
        for anterior in reversed(actual[1:]):
            if _largo([anterior] + cola) > solapamiento:
                break
            cola.insert(0, anterior)
        # Si con la cola la palabra nueva no cabe, quitamos palabras de la cola.
        while cola and _largo(cola + [palabra]) > tamano:
            cola.pop(0)
        actual = cola + [palabra]
    if actual:
        trozos.append(" ".join(actual))
    return trozos


if __name__ == "__main__":
    print(trocear_fijo("uno dos tres cuatro cinco seis", tamano=10, solapamiento=4))
