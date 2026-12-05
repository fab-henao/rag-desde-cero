"""Ejercicio 6.1 · Mensajes para reformular una pregunta de seguimiento

En un chat, la pregunta "¿Y qué ingredientes lleva?" no se entiende sola: el buscador no sabe
que hablas del Café Aurora. Antes de buscar, le pedimos al LLM una PREGUNTA AUTÓNOMA.

Tu tarea: construir los mensajes que se le envían al LLM (no llames al LLM: solo arma la lista).

Reglas:
  1. Si `historial` está vacío, devuelve [] (no hace falta reformular nada).
  2. Usa solo los últimos `max_turnos` turnos: un turno = 2 mensajes (usuario + asistente),
     es decir, los últimos `2 * max_turnos` mensajes del historial.
  3. Cada mensaje se convierte en una línea:
        "Usuario: <texto>"     si role == "user"
        "Asistente: <texto>"   si role == "assistant"
  4. El mensaje de usuario que envías al LLM tiene EXACTAMENTE este formato:

        HISTORIAL:
        Usuario: ...
        Asistente: ...

        PREGUNTA DE SEGUIMIENTO: <pregunta>

        PREGUNTA AUTÓNOMA:

     (o sea: "HISTORIAL:\n" + líneas unidas con "\n" + "\n\nPREGUNTA DE SEGUIMIENTO: " + pregunta
      + "\n\nPREGUNTA AUTÓNOMA:")
  5. Devuelve [{"role": "system", "content": SISTEMA_REFORMULAR}, {"role": "user", "content": <texto>}].

Ejemplo:
    >>> historial = [{"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
    ...              {"role": "assistant", "content": "Cuesta $3.900 [1]."}]
    >>> m = reformular_pregunta(historial, "¿Y qué ingredientes lleva?")
    >>> print(m[1]["content"])
    HISTORIAL:
    Usuario: ¿Cuánto cuesta el Café Aurora?
    Asistente: Cuesta $3.900 [1].
    <BLANKLINE>
    PREGUNTA DE SEGUIMIENTO: ¿Y qué ingredientes lleva?
    <BLANKLINE>
    PREGUNTA AUTÓNOMA:

Corrige con:  uv run curso ejercicio 6.1
"""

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
    """Devuelve los mensajes [system, user] para pedir una pregunta autónoma, o [] si no hay historial.

    historial: lista de {"role": "user"|"assistant", "content": str}, lo más antiguo primero.
    pregunta: la pregunta de seguimiento del usuario.
    max_turnos: cuántos turnos recientes incluir (cada turno son 2 mensajes).
    """
    raise NotImplementedError("TODO: construye los mensajes de reformulación")


if __name__ == "__main__":
    historial = [
        {"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
        {"role": "assistant", "content": "Cuesta $3.900 [1]."},
    ]
    for m in reformular_pregunta(historial, "¿Y qué ingredientes lleva?"):
        print(f"--- {m['role']} ---\n{m['content']}\n")
