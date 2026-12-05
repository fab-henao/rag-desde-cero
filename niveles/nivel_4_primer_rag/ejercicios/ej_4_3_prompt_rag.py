"""Ejercicio 4.3 · Construir el prompt de un RAG (contexto numerado + citas).

El paso "aumentar" de un RAG es puro manejo de texto: tomar los trozos recuperados
y armar los mensajes que recibirá el LLM. Aquí no se usa ni Ollama ni Qdrant.

Vas a escribir tres funciones:

1. `formatear_contexto(trozos)` -> str
   Cada trozo es un dict con "fuente", "texto" y (casi siempre) "seccion".
   Numera los trozos desde 1 y escribe cada uno así:

       [1] (fuente: menu.md › Bebidas de autor)
       <texto del trozo>

   - Si el trozo no tiene "seccion" (o está vacía), escribe solo `(fuente: menu.md)`.
   - Los bloques se separan con una línea en blanco ("\\n\\n").
   - Si la lista está vacía, devuelve exactamente "(sin resultados)".
   - El separador es el carácter `›` (ya está en la constante SEPARADOR).

2. `construir_mensajes(pregunta, trozos, sistema=SISTEMA)` -> list[dict]
   Devuelve exactamente dos mensajes:

       [{"role": "system", "content": sistema},
        {"role": "user", "content": "CONTEXTO:\\n<contexto>\\n\\nPREGUNTA: <pregunta>"}]

   donde <contexto> es lo que devuelve formatear_contexto(trozos).

3. `extraer_citas(respuesta)` -> list[int]
   Devuelve los números citados entre corchetes, sin repetir y ordenados.
   Acepta `[1]`, `[2][3]` y también `[1, 3]` (los modelos escriben de las dos formas).
   Un corchete sin solo números dentro (como `[nota]`) no es una cita.

Ejemplos:

    >>> extraer_citas("Cuesta $3.900 [2]. Lleva avena [1][2].")
    [1, 2]
    >>> extraer_citas("Llama al servicio técnico [1, 3].")
    [1, 3]
    >>> extraer_citas("No lo encuentro en los documentos.")
    []

Prueba tu solución con:  uv run curso ejercicio 4.3
"""
import re  # noqa: F401  (te servirá para extraer_citas)

SEPARADOR = "›"

SISTEMA = """Eres el asistente interno de Nébula Café.
Responde SOLO con la información del CONTEXTO que te entregan.
Si la respuesta no está en el contexto, responde exactamente: "No lo encuentro en los documentos."
Cita las fuentes con su número entre corchetes, por ejemplo [1] o [2][3].
Responde en español, en pocas frases."""


def formatear_contexto(trozos: list[dict]) -> str:
    """Convierte los trozos recuperados en un contexto numerado [1], [2], ... con su fuente."""
    raise NotImplementedError("TODO: numera los trozos desde 1 con el formato del enunciado")


def construir_mensajes(pregunta: str, trozos: list[dict], sistema: str = SISTEMA) -> list[dict]:
    """Arma los dos mensajes (system + user) que recibirá el LLM."""
    raise NotImplementedError("TODO: devuelve [mensaje system, mensaje user] usando formatear_contexto")


def extraer_citas(respuesta: str) -> list[int]:
    """Números citados entre corchetes en la respuesta del LLM, sin repetir y ordenados."""
    raise NotImplementedError("TODO: busca los grupos [n] o [n, m] con una expresión regular")


if __name__ == "__main__":
    trozos = [
        {"fuente": "menu.md", "seccion": "Bebidas de autor", "texto": "- **Café Aurora**: ... Precio: $3.900."},
        {"fuente": "nota.txt", "texto": "Texto sin sección."},
    ]
    print(formatear_contexto(trozos))
    print(extraer_citas("Cuesta $3.900 [1]."))
