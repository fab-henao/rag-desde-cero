"""Librería común del curso.

Todo lo que hay aquí lo vas construyendo tú en los ejercicios; esta es la versión de referencia
para que los niveles avanzados y la app final no tengan que repetir código.

    from comun import embed, similitud_coseno, trocear, buscar, responder
"""
from .config import (
    ARCHIVO_EVALUACION,
    COLECCION,
    DIR_DOCUMENTOS,
    MODELO_EMBEDDINGS,
    MODELO_LLM,
    OLLAMA_URL,
    QDRANT_URL,
    RAIZ,
)
from .llm import chat, embed, modelos_instalados, preguntar
from .texto import cargar_documentos, leer_pdf, tokenizar, trocear, trocear_documentos, trocear_markdown
from .vectores import matriz_similitud, normalizar, similitud_coseno, top_k


def __getattr__(nombre):
    """Importa lo de Qdrant y RAG solo cuando se usa (los primeros niveles no lo necesitan)."""
    import importlib

    if nombre.startswith("__"):
        raise AttributeError(nombre)
    for submodulo in ("base_vectorial", "rag"):
        modulo = importlib.import_module(f"{__name__}.{submodulo}")
        if hasattr(modulo, nombre):
            return getattr(modulo, nombre)
    raise AttributeError(nombre)
