"""Ejercicio 5.5 · Reranking con un LLM como juez.   (necesita Ollama con el LLM del curso)

La búsqueda vectorial compara vectores calculados por separado. Un reranker lee la pregunta y el trozo
JUNTOS y decide mejor si el trozo responde. Vas a usar el LLM local como juez de relevancia.

reranquear_con_llm(pregunta, trozos):
  1. Para cada trozo, arma el prompt con PROMPT_JUEZ (ya escrito) y llama al LLM con
     `chat([{"role": "user", "content": prompt}], temperatura=0.0)`.
  2. Convierte la respuesta en un número con `extraer_puntaje` (ya hecha).
  3. Crea una COPIA del trozo con la nueva clave "relevancia" (no modifiques los dicts originales).
  4. Devuelve la lista ordenada de MAYOR a MENOR relevancia. Si dos trozos empatan, conservan el orden
     en que venían (la función `sorted` de Python ya hace eso: es "estable").

Ejemplo:
    trozos = buscar("¿Qué ingredientes lleva el Eclipse?", k=4, coleccion="n5_c600")
    # la búsqueda vectorial deja primero el trozo de Alérgenos y segundo el de Bebidas de autor
    nuevos = reranquear_con_llm("¿Qué ingredientes lleva el Eclipse?", trozos)
    nuevos[0]["seccion"]     -> "Bebidas de autor"   (el que menciona la tónica)
    nuevos[0]["relevancia"]  -> un número alto, por ejemplo 9

Usa siempre el modelo configurado en el curso (`chat` ya lo hace: usa comun.config.MODELO_LLM).

Corrige con:  uv run curso ejercicio 5.5      ·  ¿Atascado?  uv run curso pista 5.5
"""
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
    raise NotImplementedError("TODO: puntúa cada trozo con el LLM, agrega 'relevancia' a una copia y ordena")
