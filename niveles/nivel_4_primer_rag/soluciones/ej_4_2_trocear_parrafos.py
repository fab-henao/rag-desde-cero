"""Ejercicio 4.2 · Trocear por párrafos (agrupando hasta un tamaño máximo).

Solución de referencia.
"""
import re
import textwrap


def cortar_en_palabras(parrafo: str, tamano_max: int) -> list[str]:
    return textwrap.wrap(parrafo, width=tamano_max, break_long_words=False, break_on_hyphens=False)


def trocear_por_parrafos(texto: str, tamano_max: int) -> list[str]:
    if tamano_max <= 0:
        raise ValueError("tamano_max debe ser mayor que 0")
    parrafos = [p.strip() for p in re.split(r"\n\s*\n", texto) if p.strip()]
    trozos: list[str] = []
    actual = ""
    for parrafo in parrafos:
        if len(parrafo) > tamano_max:
            if actual:
                trozos.append(actual)
                actual = ""
            trozos.extend(cortar_en_palabras(parrafo, tamano_max))
        elif not actual:
            actual = parrafo
        elif len(actual) + 2 + len(parrafo) <= tamano_max:
            actual = f"{actual}\n\n{parrafo}"
        else:
            trozos.append(actual)
            actual = parrafo
    if actual:
        trozos.append(actual)
    return trozos


if __name__ == "__main__":
    ejemplo = "Primer párrafo.\n\nSegundo párrafo.\n\n\nTercero, un poco más largo."
    print(trocear_por_parrafos(ejemplo, tamano_max=40))
