"""Solución de referencia del ejercicio 1.2 · ¿Cabe en la ventana de contexto?"""
import math

CARACTERES_POR_TOKEN = 4


def estimar_tokens(texto: str) -> int:
    """Estima cuántos tokens ocupa `texto` con la regla de ~4 caracteres por token (redondeando hacia arriba)."""
    return math.ceil(len(texto) / CARACTERES_POR_TOKEN)


def cabe_en_contexto(textos: list[str], limite_tokens: int) -> bool:
    """True si la suma de los tokens estimados de todos los textos no supera `limite_tokens`."""
    total = sum(estimar_tokens(t) for t in textos)
    return total <= limite_tokens


if __name__ == "__main__":
    from comun import cargar_documentos

    textos = [d["texto"] for d in cargar_documentos()]
    total = sum(estimar_tokens(t) for t in textos)
    print(f"Los {len(textos)} documentos de Nébula Café ocupan ~{total} tokens (estimados).")
    for limite in [2048, 4096, 8192]:
        print(f"  ¿Caben en una ventana de {limite}? {cabe_en_contexto(textos, limite)}")
