"""Solución de referencia · Ejercicio 3.1 · Búsqueda por palabras clave"""
import re
import unicodedata

PALABRAS_VACIAS = {
    "a", "al", "con", "de", "del", "el", "en", "es", "la", "las", "lo", "los", "mi", "o", "para",
    "por", "que", "se", "su", "un", "una", "y", "hay", "puedo", "cual", "como", "donde", "cuanto", "cuantos",
}


def palabras(texto: str) -> set[str]:
    """Conjunto de palabras en minúsculas, sin tildes y sin palabras vacías."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", texto)) - PALABRAS_VACIAS


def busqueda_por_palabras(consulta: str, textos: list[str], k: int = 3) -> list[tuple[int, int]]:
    """Devuelve hasta k pares (indice, coincidencias), de más a menos coincidencias."""
    q = palabras(consulta)
    pares = []
    for i, texto in enumerate(textos):
        coincidencias = len(q & palabras(texto))
        if coincidencias > 0:
            pares.append((i, coincidencias))
    pares.sort(key=lambda p: (-p[1], p[0]))
    return pares[:k]
