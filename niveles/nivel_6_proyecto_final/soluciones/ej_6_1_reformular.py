"""Ejercicio 6.1 · SOLUCIÓN de referencia: mensajes para reformular una pregunta de seguimiento."""

SISTEMA_REFORMULAR = """Reescribes preguntas de seguimiento para que se entiendan solas, sin leer la conversación.
Agrega a la pregunta el tema concreto del que se viene hablando en el historial (producto, código, lugar, persona).
Si la pregunta trata de un tema nuevo que no aparece en el historial, devuélvela igual.
NO respondas la pregunta. Devuelve SOLO la pregunta reescrita, en una línea, en español.

Ejemplo:
HISTORIAL:
Usuario: ¿A qué hora abre la biblioteca central?
Asistente: Abre a las 9:00.
PREGUNTA DE SEGUIMIENTO: ¿y los sábados?
PREGUNTA AUTÓNOMA: ¿A qué hora abre la biblioteca central los sábados?"""


def reformular_pregunta(historial: list[dict], pregunta: str, max_turnos: int = 3) -> list[dict]:
    """Devuelve los mensajes [system, user] para pedir una pregunta autónoma, o [] si no hay historial."""
    if not historial:
        return []
    lineas = []
    for mensaje in historial[-2 * max_turnos :]:
        quien = "Usuario" if mensaje["role"] == "user" else "Asistente"
        lineas.append(f"{quien}: {mensaje['content']}")
    texto = (
        "HISTORIAL:\n" + "\n".join(lineas) + f"\n\nPREGUNTA DE SEGUIMIENTO: {pregunta}" + "\n\nPREGUNTA AUTÓNOMA:"
    )
    return [{"role": "system", "content": SISTEMA_REFORMULAR}, {"role": "user", "content": texto}]


if __name__ == "__main__":
    historial = [
        {"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
        {"role": "assistant", "content": "Cuesta $3.900 [1]."},
    ]
    for m in reformular_pregunta(historial, "¿Y qué ingredientes lleva?"):
        print(f"--- {m['role']} ---\n{m['content']}\n")
