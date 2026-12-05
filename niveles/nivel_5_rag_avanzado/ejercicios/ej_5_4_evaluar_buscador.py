"""Ejercicio 5.4 · Evaluar un buscador completo.

Vas a escribir la función que te permite comparar CUALQUIER configuración de búsqueda (vectorial,
BM25, híbrida, con reranking...) con un solo comando. Es el corazón de un experimento A/B.

evaluar_buscador(funcion_busqueda, dataset, k) recibe:
  - funcion_busqueda(pregunta: str, k: int) -> list[dict]
        Cualquier función que devuelva trozos con al menos "fuente" y "texto".
        Por ejemplo:  lambda p, k: buscar(p, k=k, coleccion="n5_c600")
  - dataset: lista de ítems con el formato de datos/evaluacion.json:
        {"id": "e01", "pregunta": "¿Cuánto cuesta el Café Aurora?", "fuente": "menu.md", "debe_contener": "$3.900"}
        Los ítems con "fuera_de_dominio": true se SALTAN (no se buscan ni cuentan).
  - k: cuántos trozos pedir. Si la función devuelve más de k, usa solo los k primeros.

Y devuelve un dict con estas claves exactas:
  - "hit_rate":    fracción de preguntas con al menos un trozo relevante en los k primeros.
  - "mrr":         promedio de 1/posición del primer relevante (0 si no hay ninguno).
  - "precision":   promedio de (trozos relevantes en los k primeros) / k.
  - "n_preguntas": cuántas preguntas se evaluaron (sin contar las fuera de dominio).
  - "fallos":      lista con el "id" de las preguntas sin ningún relevante, en el orden del dataset.
Si no hay ninguna pregunta que evaluar: métricas en 0.0, n_preguntas 0 y fallos [].

Para decidir si un trozo es relevante usa la función ya hecha `es_relevante(trozo, item)`.

Ejemplo de uso real (cuando lo termines):
    import json
    from comun.base_vectorial import buscar
    from comun.config import ARCHIVO_EVALUACION
    dataset = json.loads(ARCHIVO_EVALUACION.read_text(encoding="utf-8"))["preguntas"]
    print(evaluar_buscador(lambda p, k: buscar(p, k=k, coleccion="n5_c600"), dataset, k=4))

Corrige con:  uv run curso ejercicio 5.4      ·  ¿Atascado?  uv run curso pista 5.4
"""
from collections.abc import Callable


def es_relevante(trozo: dict, item: dict) -> bool:
    """(Ya hecha) True si el trozo viene de la fuente correcta y contiene el fragmento esperado."""
    if item.get("fuera_de_dominio") or not item.get("debe_contener"):
        return False
    return trozo.get("fuente") == item.get("fuente") and item["debe_contener"] in trozo.get("texto", "")


def evaluar_buscador(funcion_busqueda: Callable[[str, int], list[dict]], dataset: list[dict], k: int = 4) -> dict:
    """Evalúa una función de búsqueda sobre un conjunto de evaluación con el formato de evaluacion.json."""
    raise NotImplementedError("TODO: recorre el dataset, busca, marca relevantes y calcula las métricas")
