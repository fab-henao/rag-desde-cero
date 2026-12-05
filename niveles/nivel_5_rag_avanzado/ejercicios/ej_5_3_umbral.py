"""Ejercicio 5.3 · Umbral de score y preguntas fuera de dominio.

La búsqueda SIEMPRE devuelve k trozos, aunque la pregunta no tenga nada que ver con Nébula Café.
Con un umbral de score el RAG puede decir "No lo encuentro en los documentos" sin llamar al LLM.

Cada resultado es un dict como los que devuelve `comun.buscar`, con al menos la clave "score"
(similitud coseno). Ejemplo real con la colección del nivel:

    resultados_aurora = [
        {"fuente": "menu.md", "seccion": "Bebidas de autor", "texto": "...Café Aurora... $3.900.", "score": 0.710},
        {"fuente": "menu.md", "seccion": "Cafés clásicos",   "texto": "...",                       "score": 0.653},
    ]
    resultados_francia = [   # "¿Cuál es la capital de Francia?"
        {"fuente": "menu.md", "seccion": "Sin cafeína", "texto": "...", "score": 0.327},
    ]

    filtrar_por_umbral(resultados_aurora, 0.68)  -> solo el primero (0.710 >= 0.68; 0.653 < 0.68)
    es_fuera_de_dominio(resultados_aurora, 0.40)  -> False
    es_fuera_de_dominio(resultados_francia, 0.40) -> True
    es_fuera_de_dominio([], 0.40)                 -> True   (sin resultados no hay nada que responder)

Detalles:
  - Un score IGUAL al umbral se acepta (>=).
  - No asumas que los resultados vienen ordenados por score.
  - No modifiques la lista original.

Corrige con:  uv run curso ejercicio 5.3      ·  ¿Atascado?  uv run curso pista 5.3
"""


def filtrar_por_umbral(resultados: list[dict], umbral: float) -> list[dict]:
    """Devuelve solo los trozos con score >= umbral, en el mismo orden en que venían."""
    raise NotImplementedError("TODO: quédate con los trozos cuyo t['score'] sea >= umbral")


def es_fuera_de_dominio(resultados: list[dict], umbral: float) -> bool:
    """True si no hay resultados o si el MEJOR score es menor que el umbral."""
    raise NotImplementedError("TODO: lista vacía o mejor score < umbral -> True")
