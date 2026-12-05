"""Solución de referencia del ejercicio 1.3 · Responde con un documento."""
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
    documento = Path(ruta_doc).read_text(encoding="utf-8")          # 1. recuperar (a mano)
    mensajes = [                                                     # 2. aumentar
        {"role": "system", "content": SISTEMA},
        {"role": "user", "content": f"CONTEXTO:\n{documento}\n\nPREGUNTA: {pregunta}"},
    ]
    return chat(mensajes, temperatura=0)                             # 3. generar


if __name__ == "__main__":
    print(responder_con_documento("¿Cuánto cuesta el Café Aurora?", DIR_DOCUMENTOS / "menu.md"))
    print(responder_con_documento("¿Qué significa el código E-47?", DIR_DOCUMENTOS / "maquina_vesta_3000.md"))
