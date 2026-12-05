"""El pipeline RAG completo: recuperar -> aumentar el prompt -> generar. Lo construyes en el nivel 4."""
from collections.abc import Iterator

from .llm import chat

SISTEMA_RAG = """Eres el asistente interno de Nébula Café.
Responde SOLO con la información del CONTEXTO que te entregan.
Si la respuesta no está en el contexto, responde exactamente: "No lo encuentro en los documentos."
Cita las fuentes con su número entre corchetes, por ejemplo [1] o [2][3].
Responde en español, en pocas frases."""


def formatear_contexto(trozos: list[dict]) -> str:
    bloques = []
    for i, t in enumerate(trozos, start=1):
        origen = f"{t['fuente']} › {t['seccion']}" if t.get("seccion") else t["fuente"]
        bloques.append(f"[{i}] (fuente: {origen})\n{t['texto']}")
    return "\n\n".join(bloques)


def construir_mensajes(pregunta: str, trozos: list[dict], sistema: str = SISTEMA_RAG) -> list[dict]:
    contexto = formatear_contexto(trozos)
    return [
        {"role": "system", "content": sistema},
        {"role": "user", "content": f"CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}"},
    ]


def responder(
    pregunta: str,
    trozos: list[dict],
    stream: bool = False,
    sistema: str = SISTEMA_RAG,
    **kwargs,
) -> str | Iterator[str]:
    """Genera la respuesta usando los trozos recuperados como contexto."""
    return chat(construir_mensajes(pregunta, trozos, sistema), stream=stream, **kwargs)
