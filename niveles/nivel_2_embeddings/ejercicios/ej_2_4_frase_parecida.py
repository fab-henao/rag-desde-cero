"""Ejercicio 2.4 · La frase más parecida (con embeddings reales)

¡Tu primer buscador semántico! Dada una consulta y una lista de frases candidatas,
vas a usar el modelo bge-m3 (a través de Ollama) para encontrar la candidata que
significa lo más parecido a la consulta, aunque no comparta palabras (ni idioma).

1. ranking(frase, candidatas): devuelve una lista de tuplas (candidata, similitud)
   ordenada de MÁS a MENOS parecida. Debe incluir todas las candidatas, una vez cada una,
   y la similitud debe ser la similitud coseno como float de Python (usa float(...):
   los cálculos de numpy devuelven tipos como np.float32, que no cuentan).
   Si `candidatas` está vacía, lanza ValueError.

2. frase_mas_parecida(frase, candidatas): devuelve la tupla (candidata, similitud) ganadora.

Ejemplo con frases de las preguntas frecuentes de Nébula Café:

    candidatas = [
        "Se admiten perros y gatos con correa o transportín en la terraza.",
        "El wifi es gratuito. La red se llama Nebula-Clientes.",
        "Cada persona tiene 15 días hábiles de vacaciones al año.",
    ]
    frase_mas_parecida("Can I bring my dog?", candidatas)
    -> ("Se admiten perros y gatos con correa o transportín en la terraza.", 0.66...)

Ya tienes importada la función `embed` de comun (la que viste en la lección 2):
    embed(["texto 1", "texto 2"])  ->  matriz numpy de forma (2, 1024)

Consejo: calcula todos los embeddings con UNA sola llamada a embed (es mucho más rápido).
Puedes usar tu similitud_coseno del ejercicio 2.1 o escribirla aquí de nuevo.

Necesitas Ollama encendido con bge-m3. Corrige con:  uv run curso ejercicio 2.4
"""
import numpy as np

from comun import embed


def ranking(frase: str, candidatas: list[str]) -> list[tuple[str, float]]:
    """Devuelve [(candidata, similitud), ...] ordenado de más a menos parecida a `frase`."""
    raise NotImplementedError("TODO: embed de la frase y las candidatas, similitud coseno y ordenar")


def frase_mas_parecida(frase: str, candidatas: list[str]) -> tuple[str, float]:
    """Devuelve (candidata, similitud) de la candidata más parecida a `frase`."""
    raise NotImplementedError("TODO: usa ranking() y devuelve el primer elemento")


if __name__ == "__main__":
    # Prueba tus funciones con: uv run python niveles/nivel_2_embeddings/ejercicios/ej_2_4_frase_parecida.py
    candidatas = [
        "Se admiten perros y gatos con correa o transportín en la terraza.",
        "El wifi es gratuito. La red se llama Nebula-Clientes.",
        "Cada persona tiene 15 días hábiles de vacaciones al año.",
    ]
    for texto, similitud in ranking("Can I bring my dog?", candidatas):
        print(f"{similitud:.3f}  {texto}")
