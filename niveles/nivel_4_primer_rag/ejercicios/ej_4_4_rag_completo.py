"""Ejercicio 4.4 · Tu RAG completo, de punta a punta (usa Ollama y Qdrant de verdad).

Ahora juntas todo lo del nivel usando la librería `comun`:

    documentos ─► trozos ─► Qdrant (n4_ejercicio) ─► buscar ─► responder ─► {respuesta, fuentes}

Vas a escribir tres funciones:

1. `indexar_corpus()` -> int
   Carga los documentos de Nébula Café (`cargar_documentos()`), los trocea con
   `trocear_documentos(docs, tamano=600, solapamiento=100)` y los indexa en la
   colección COLECCION con `indexar(trozos, coleccion=COLECCION, recrear=True)`.
   Devuelve cuántos trozos indexó.

2. `fuentes_unicas(trozos)` -> list[str]   (función pura, sin servicios)
   Devuelve los nombres de archivo ("fuente") de los trozos, sin repetir y en el
   orden en que aparecen por primera vez.

       >>> fuentes_unicas([{"fuente": "menu.md"}, {"fuente": "historia.md"}, {"fuente": "menu.md"}])
       ['menu.md', 'historia.md']

3. `rag_completo(pregunta, k=4)` -> dict
   a. Recupera con `buscar(pregunta, k=k, coleccion=COLECCION)`.
   b. Si no hay trozos o el mejor score (`trozos[0]["score"]`) es menor que UMBRAL,
      NO llames al LLM: devuelve {"respuesta": NO_LO_ENCUENTRO, "fuentes": []}.
   c. Si no, genera con `responder(pregunta, trozos, temperatura=0.1)`.
   d. Devuelve {"respuesta": <texto>, "fuentes": fuentes_unicas(trozos)}.
   (Puedes agregar más claves si quieres, por ejemplo "trozos".)

Antes de corregir, comprueba que Ollama y Qdrant están encendidos.
Prueba tu solución con:  uv run curso ejercicio 4.4
"""
from comun import buscar, cargar_documentos, indexar, responder, trocear_documentos  # noqa: F401

COLECCION = "n4_ejercicio"
UMBRAL = 0.40
NO_LO_ENCUENTRO = "No lo encuentro en los documentos."


def indexar_corpus() -> int:
    """Carga, trocea e indexa todos los documentos en COLECCION. Devuelve el número de trozos."""
    raise NotImplementedError("TODO: cargar_documentos -> trocear_documentos -> indexar(..., recrear=True)")


def fuentes_unicas(trozos: list[dict]) -> list[str]:
    """Fuentes de los trozos, sin repetir, en orden de primera aparición."""
    raise NotImplementedError("TODO: recorre los trozos y guarda cada 'fuente' nueva una sola vez")


def rag_completo(pregunta: str, k: int = 4) -> dict:
    """Responde una pregunta con RAG. Devuelve {"respuesta": str, "fuentes": list[str]}."""
    raise NotImplementedError("TODO: buscar -> (umbral) -> responder -> diccionario con respuesta y fuentes")


if __name__ == "__main__":
    print("Indexando...", indexar_corpus(), "trozos")
    for p in ["¿Cuánto cuesta el Café Aurora?", "¿Cuál es la capital de Francia?"]:
        print(p, "->", rag_completo(p))
