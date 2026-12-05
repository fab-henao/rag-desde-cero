"""Ejercicio 6.3 · Responder dentro de una conversación (usa la IA real)

Vas a escribir el "corazón" de la app de chat: la función que recibe el historial y una
pregunta nueva, y devuelve la respuesta con sus fuentes.

    historial + pregunta ──▶ (1) pregunta autónoma ──▶ (2) buscar en Qdrant ──▶ (3) responder

Pasos de responder_en_conversacion(historial, pregunta, k=4):
  1. Pregunta autónoma:
       - si `historial` está vacío → la pregunta autónoma es la misma `pregunta` (¡no llames al LLM!).
       - si no → usa `mensajes_reformulacion(historial, pregunta)` (ya hecha abajo), pásale esos
         mensajes a `chat(..., temperatura=0.0)` y limpia el resultado con `limpiar(texto, pregunta)`.
  2. Busca `k` trozos con la pregunta AUTÓNOMA en la colección COLECCION_EJERCICIO (`buscar` de comun).
  3. Genera la respuesta con `responder(autonoma, trozos, temperatura=0.0)` de comun.
  4. Devuelve un diccionario:
       {"pregunta_autonoma": str, "respuesta": str,
        "fuentes": [nombre de archivo de cada trozo, en orden], "trozos": lista de trozos}
  No modifiques el historial que recibes.

Necesitas Ollama y Qdrant encendidos. La colección "n6_ejercicio" se prepara sola con
`preparar_coleccion()` (las pruebas la llaman por ti).

Ejemplo (los textos exactos pueden variar):
    >>> h = [{"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
    ...      {"role": "assistant", "content": "El Café Aurora cuesta $3.900 [1]."}]
    >>> r = responder_en_conversacion(h, "¿Y qué ingredientes lleva?")
    >>> r["pregunta_autonoma"]
    '¿Qué ingredientes lleva el Café Aurora?'
    >>> r["fuentes"][0]
    'menu.md'

Corrige con:  uv run curso ejercicio 6.3
"""
from comun import buscar, cargar_documentos, chat, cliente_qdrant, indexar, responder, trocear_documentos  # noqa: F401

COLECCION_EJERCICIO = "n6_ejercicio"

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


# ---------------------------------------------------------------- funciones de apoyo (ya hechas)
def preparar_coleccion() -> int:
    """Indexa los documentos de Nébula Café en COLECCION_EJERCICIO si está vacía. Devuelve cuántos trozos hay."""
    qc = cliente_qdrant()
    if not qc.collection_exists(COLECCION_EJERCICIO) or qc.count(COLECCION_EJERCICIO).count == 0:
        indexar(trocear_documentos(cargar_documentos()), COLECCION_EJERCICIO)
    return qc.count(COLECCION_EJERCICIO).count


def mensajes_reformulacion(historial: list[dict], pregunta: str, max_turnos: int = 3) -> list[dict]:
    """La solución del ejercicio 6.1: mensajes [system, user] para pedir la pregunta autónoma."""
    if not historial:
        return []
    lineas = [
        f"{'Usuario' if m['role'] == 'user' else 'Asistente'}: {m['content']}" for m in historial[-2 * max_turnos :]
    ]
    texto = "HISTORIAL:\n" + "\n".join(lineas) + f"\n\nPREGUNTA DE SEGUIMIENTO: {pregunta}\n\nPREGUNTA AUTÓNOMA:"
    return [{"role": "system", "content": SISTEMA_REFORMULAR}, {"role": "user", "content": texto}]


def limpiar(texto: str, pregunta_original: str) -> str:
    """Quita comillas, asteriscos y prefijos que a veces agrega el modelo. Se queda con la primera línea útil."""
    for linea in texto.strip().splitlines():
        linea = linea.strip().strip('"“”«»*').strip().removeprefix("PREGUNTA AUTÓNOMA:").strip()
        if linea:
            return linea
    return pregunta_original


# ---------------------------------------------------------------- tu tarea
def responder_en_conversacion(historial: list[dict], pregunta: str, k: int = 4) -> dict:
    """Reformula (si hay historial), busca k trozos en COLECCION_EJERCICIO y responde.

    Devuelve {"pregunta_autonoma", "respuesta", "fuentes", "trozos"}.
    """
    raise NotImplementedError("TODO: reformular → buscar → responder")


if __name__ == "__main__":
    preparar_coleccion()
    h = [
        {"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
        {"role": "assistant", "content": "El Café Aurora cuesta $3.900 [1]."},
    ]
    r = responder_en_conversacion(h, "¿Y qué ingredientes lleva?")
    print("Pregunta autónoma:", r["pregunta_autonoma"])
    print("Respuesta:", r["respuesta"])
    print("Fuentes:", r["fuentes"])
