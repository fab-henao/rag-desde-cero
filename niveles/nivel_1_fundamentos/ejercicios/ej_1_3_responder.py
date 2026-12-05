"""Ejercicio 1.3 · Responde con un documento (tu primer RAG manual)

En la lección 3 viste que el modelo deja de inventar cuando le pegas el documento correcto en el prompt.
Ahora lo programas tú, como una función reutilizable.

Escribe `responder_con_documento(pregunta, ruta_doc)` que:

1. RECUPERAR (a mano): lee el archivo `ruta_doc` (texto en UTF-8). `ruta_doc` puede ser un str o un Path.
2. AUMENTAR: arma la lista de mensajes:
       - un mensaje "system" con el texto de la constante SISTEMA (ya está escrita abajo),
       - un mensaje "user" con el documento y la pregunta:  "CONTEXTO:\n<documento>\n\nPREGUNTA: <pregunta>"
3. GENERAR: envía los mensajes al LLM con `chat(mensajes, temperatura=0)` y devuelve el texto de la respuesta.

Ejemplo (la respuesta exacta puede variar, pero debe decir el precio correcto):

    >>> responder_con_documento("¿Cuánto cuesta el Café Aurora?", DIR_DOCUMENTOS / "menu.md")
    'El Café Aurora cuesta $3.900.'

Este ejercicio NECESITA Ollama encendido con el modelo del curso.
Corrige con:   uv run curso ejercicio 1.3
"""
from pathlib import Path

from comun.config import DIR_DOCUMENTOS
from comun.llm import chat

SISTEMA = (
    "Eres el asistente interno de Nébula Café. Responde SOLO con la información del CONTEXTO. "
    "Si la respuesta no está en el contexto, responde exactamente: 'No lo encuentro en el documento.' "
    "Responde en español, en una o dos frases."
)


def responder_con_documento(pregunta: str, ruta_doc: str | Path) -> str:
    """Lee el documento, lo usa como contexto en el prompt y devuelve la respuesta del LLM."""
    raise NotImplementedError("TODO: leer el documento, armar los mensajes y llamar a chat(...)")


if __name__ == "__main__":
    # Prueba a mano: uv run python niveles/nivel_1_fundamentos/ejercicios/ej_1_3_responder.py
    print(responder_con_documento("¿Cuánto cuesta el Café Aurora?", DIR_DOCUMENTOS / "menu.md"))
    print(responder_con_documento("¿Qué significa el código E-47?", DIR_DOCUMENTOS / "maquina_vesta_3000.md"))
