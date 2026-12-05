"""Ejercicio 5.5 · Reranking con un LLM como juez.  (SOLUCIÓN DE REFERENCIA)"""
import re

from comun import chat

PROMPT_JUEZ = """Eres un juez de relevancia para un buscador.
Pregunta: {pregunta}

Trozo de documento:
\"\"\"{texto}\"\"\"

¿Cuánto ayuda este trozo a responder la pregunta? Responde SOLO con un número entero del 0 al 10
(0 = no tiene nada que ver, 10 = contiene la respuesta exacta). No escribas nada más."""


def extraer_puntaje(respuesta: str) -> int:
    """(Ya hecha) Saca el primer número entero de la respuesta del LLM y lo limita a 0..10. Sin número -> 0."""
    numero = re.search(r"\d+", respuesta or "")
    return max(0, min(int(numero.group()), 10)) if numero else 0


def reranquear_con_llm(pregunta: str, trozos: list[dict]) -> list[dict]:
    """Devuelve COPIAS de los trozos con la clave 'relevancia' (0-10), ordenadas de mayor a menor relevancia."""
    puntuados = []
    for trozo in trozos:
        prompt = PROMPT_JUEZ.format(pregunta=pregunta, texto=trozo["texto"])
        respuesta = chat([{"role": "user", "content": prompt}], temperatura=0.0)
        puntuados.append({**trozo, "relevancia": extraer_puntaje(respuesta)})
    return sorted(puntuados, key=lambda t: -t["relevancia"])
