"""Ejercicio 5.4 · Evaluar un buscador completo.  (SOLUCIÓN DE REFERENCIA)"""
from collections.abc import Callable


def es_relevante(trozo: dict, item: dict) -> bool:
    """(Ya hecha) True si el trozo viene de la fuente correcta y contiene el fragmento esperado."""
    if item.get("fuera_de_dominio") or not item.get("debe_contener"):
        return False
    return trozo.get("fuente") == item.get("fuente") and item["debe_contener"] in trozo.get("texto", "")


def evaluar_buscador(funcion_busqueda: Callable[[str, int], list[dict]], dataset: list[dict], k: int = 4) -> dict:
    """Evalúa una función de búsqueda sobre un conjunto de evaluación con el formato de evaluacion.json."""
    n = 0
    suma_hit = suma_rr = suma_precision = 0.0
    fallos: list[str] = []
    for item in dataset:
        if item.get("fuera_de_dominio"):
            continue
        n += 1
        resultados = funcion_busqueda(item["pregunta"], k)[:k]
        marcas = [es_relevante(t, item) for t in resultados]
        posicion = next((i for i, ok in enumerate(marcas, start=1) if ok), None)
        if posicion is None:
            fallos.append(item["id"])
        else:
            suma_hit += 1
            suma_rr += 1 / posicion
        suma_precision += sum(marcas) / k
    if n == 0:
        return {"hit_rate": 0.0, "mrr": 0.0, "precision": 0.0, "n_preguntas": 0, "fallos": []}
    return {
        "hit_rate": suma_hit / n,
        "mrr": suma_rr / n,
        "precision": suma_precision / n,
        "n_preguntas": n,
        "fallos": fallos,
    }
