"""Ejercicio 1.1 · Arma la conversación con roles

Cuando hablas con un LLM por código no le mandas un texto suelto: le mandas una LISTA DE MENSAJES,
cada uno con un rol ("system" o "user") y un contenido.

Escribe la función `construir_mensajes(pregunta, contexto, sistema)` que arme esa lista:

1. Si `sistema` trae texto (no es None ni una cadena vacía o solo espacios), el PRIMER mensaje es
       {"role": "system", "content": sistema}
2. Después va SIEMPRE un mensaje de usuario:
   - si hay `contexto` (no es None ni vacío), su contenido es exactamente:
         "CONTEXTO:\n" + contexto + "\n\nPREGUNTA: " + pregunta
   - si no hay contexto, su contenido es solo la pregunta.

Ejemplos:

    >>> construir_mensajes("¿Cuánto cuesta el Café Aurora?")
    [{'role': 'user', 'content': '¿Cuánto cuesta el Café Aurora?'}]

    >>> construir_mensajes("¿Precio?", contexto="Café Aurora: $3.900", sistema="Sé breve.")
    [{'role': 'system', 'content': 'Sé breve.'},
     {'role': 'user', 'content': 'CONTEXTO:\nCafé Aurora: $3.900\n\nPREGUNTA: ¿Precio?'}]

Este formato (CONTEXTO arriba, PREGUNTA abajo) es el paso "Aumentar" de RAG: lo usarás en todo el curso.

Corrige con:   uv run curso ejercicio 1.1
"""


def construir_mensajes(pregunta: str, contexto: str | None = None, sistema: str | None = None) -> list[dict]:
    """Devuelve la lista de mensajes [{"role": ..., "content": ...}] lista para enviar al LLM."""
    raise NotImplementedError("TODO: arma la lista de mensajes (system opcional + user)")


if __name__ == "__main__":
    # Prueba rápida a mano: uv run python niveles/nivel_1_fundamentos/ejercicios/ej_1_1_mensajes.py
    for m in construir_mensajes("¿Cuánto cuesta el Café Aurora?", "Café Aurora: $3.900", "Responde breve."):
        print(m)
