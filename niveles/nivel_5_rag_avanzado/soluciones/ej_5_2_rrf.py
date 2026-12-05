"""Ejercicio 5.2 · Reciprocal Rank Fusion (RRF).  (SOLUCIÓN DE REFERENCIA)

fusion_rrf(listas, k, constante) combina varios rankings de ids:
    puntaje(id) = suma, sobre cada lista donde aparece, de 1 / (constante + posición)
con posiciones que empiezan en 1. Devuelve los k mejores como lista de tuplas (id, puntaje),
de mayor a menor puntaje; si dos ids empatan, va primero el menor en orden alfabético.
"""


def fusion_rrf(listas: list[list[str]], k: int = 4, constante: int = 60) -> list[tuple[str, float]]:
    """Fusiona rankings con RRF y devuelve los k mejores [(id, puntaje), ...]."""
    puntos: dict[str, float] = {}
    for lista in listas:
        for posicion, id_ in enumerate(lista, start=1):
            puntos[id_] = puntos.get(id_, 0.0) + 1.0 / (constante + posicion)
    return sorted(puntos.items(), key=lambda par: (-par[1], par[0]))[:k]
