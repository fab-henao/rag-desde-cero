"""Hablar con la IA local (Ollama): convertir texto en vectores y generar texto.

Lo construyes paso a paso en los niveles 2 y 4; aquí queda la versión "oficial"
para reutilizarla en los niveles siguientes y en la app final.
"""
from collections.abc import Iterator

import numpy as np
import ollama

from .config import MODELO_EMBEDDINGS, MODELO_LLM, OLLAMA_URL

cliente_ollama = ollama.Client(host=OLLAMA_URL)


def embed(textos: str | list[str], modelo: str | None = None) -> np.ndarray:
    """Convierte uno o varios textos en vectores.

    Devuelve siempre una matriz de forma (n_textos, dimensiones), aunque pases un solo texto.
    """
    if isinstance(textos, str):
        textos = [textos]
    respuesta = cliente_ollama.embed(model=modelo or MODELO_EMBEDDINGS, input=textos)
    return np.array(respuesta.embeddings, dtype=np.float32)


def chat(
    mensajes: list[dict],
    modelo: str | None = None,
    temperatura: float = 0.2,
    stream: bool = False,
) -> str | Iterator[str]:
    """Envía una conversación al LLM.

    mensajes: [{"role": "system"|"user"|"assistant", "content": "..."}]
    stream=False -> devuelve el texto completo.
    stream=True  -> devuelve un generador que va entregando el texto a trozos.
    """
    opciones = {"temperature": temperatura}
    if not stream:
        r = cliente_ollama.chat(model=modelo or MODELO_LLM, messages=mensajes, options=opciones)
        return r.message.content

    def _generador() -> Iterator[str]:
        for parte in cliente_ollama.chat(
            model=modelo or MODELO_LLM, messages=mensajes, options=opciones, stream=True
        ):
            yield parte.message.content

    return _generador()


def preguntar(pregunta: str, sistema: str | None = None, **kwargs) -> str:
    """Atajo: una sola pregunta al LLM, sin contexto. Devuelve el texto."""
    mensajes = []
    if sistema:
        mensajes.append({"role": "system", "content": sistema})
    mensajes.append({"role": "user", "content": pregunta})
    return chat(mensajes, **kwargs)


def modelos_instalados() -> list[str]:
    """Nombres de los modelos que tienes descargados en Ollama."""
    return [m.model for m in cliente_ollama.list().models]
