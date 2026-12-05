"""Ejercicio 1.2 · ¿Cabe en la ventana de contexto?

Contar tokens "de verdad" exige llamar al modelo (como en la lección 2). Pero muchas veces basta con una
ESTIMACIÓN rápida, sin servicios: la regla práctica de **1 token ≈ 4 caracteres**.

Escribe dos funciones:

1. `estimar_tokens(texto)` -> int
   Cantidad de caracteres dividida entre 4, redondeada HACIA ARRIBA (un pedacito de token cuenta como
   un token entero). Un texto vacío ocupa 0 tokens.

       >>> estimar_tokens("")
       0
       >>> estimar_tokens("hola")        # 4 caracteres
       1
       >>> estimar_tokens("abcde")       # 5 caracteres -> 1,25 -> 2
       2
       >>> estimar_tokens("El Café Aurora cuesta $3.900.")   # 29 caracteres -> 7,25 -> 8
       8

2. `cabe_en_contexto(textos, limite_tokens)` -> bool
   Suma la estimación de CADA texto de la lista (por separado) y devuelve True si el total es menor o
   igual que `limite_tokens`.

       >>> cabe_en_contexto(["abcde", "abcde"], 4)   # 2 + 2 = 4 <= 4
       True
       >>> cabe_en_contexto(["abcde", "abcde"], 3)   # 4 > 3
       False

Al final de este archivo hay un bloque que usa tus funciones con los documentos reales de Nébula Café.

Corrige con:   uv run curso ejercicio 1.2
"""
import math  # te servirá para redondear hacia arriba

CARACTERES_POR_TOKEN = 4


def estimar_tokens(texto: str) -> int:
    """Estima cuántos tokens ocupa `texto` con la regla de ~4 caracteres por token (redondeando hacia arriba)."""
    raise NotImplementedError("TODO: divide los caracteres entre CARACTERES_POR_TOKEN y redondea hacia arriba")


def cabe_en_contexto(textos: list[str], limite_tokens: int) -> bool:
    """True si la suma de los tokens estimados de todos los textos no supera `limite_tokens`."""
    raise NotImplementedError("TODO: suma estimar_tokens de cada texto y compáralo con el límite")


if __name__ == "__main__":
    # Prueba con los documentos reales: uv run python niveles/nivel_1_fundamentos/ejercicios/ej_1_2_tokens.py
    from comun import cargar_documentos

    textos = [d["texto"] for d in cargar_documentos()]
    total = sum(estimar_tokens(t) for t in textos)
    print(f"Los {len(textos)} documentos de Nébula Café ocupan ~{total} tokens (estimados).")
    for limite in [2048, 4096, 8192]:
        print(f"  ¿Caben en una ventana de {limite}? {cabe_en_contexto(textos, limite)}")
