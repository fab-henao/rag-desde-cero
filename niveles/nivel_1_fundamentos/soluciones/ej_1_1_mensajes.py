"""Solución de referencia del ejercicio 1.1 · Arma la conversación con roles."""


def construir_mensajes(pregunta: str, contexto: str | None = None, sistema: str | None = None) -> list[dict]:
    """Devuelve la lista de mensajes [{"role": ..., "content": ...}] lista para enviar al LLM."""
    mensajes = []
    if sistema and sistema.strip():
        mensajes.append({"role": "system", "content": sistema})
    if contexto and contexto.strip():
        contenido = f"CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}"
    else:
        contenido = pregunta
    mensajes.append({"role": "user", "content": contenido})
    return mensajes


if __name__ == "__main__":
    for m in construir_mensajes("¿Cuánto cuesta el Café Aurora?", "Café Aurora: $3.900", "Responde breve."):
        print(m)
