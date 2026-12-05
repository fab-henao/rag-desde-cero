"""Ejercicio 5.3 · Umbral de score y preguntas fuera de dominio.  (SOLUCIÓN DE REFERENCIA)"""


def filtrar_por_umbral(resultados: list[dict], umbral: float) -> list[dict]:
    """Devuelve solo los trozos con score >= umbral, en el mismo orden en que venían."""
    return [t for t in resultados if t["score"] >= umbral]


def es_fuera_de_dominio(resultados: list[dict], umbral: float) -> bool:
    """True si no hay resultados o si el MEJOR score es menor que el umbral."""
    return len(filtrar_por_umbral(resultados, umbral)) == 0
