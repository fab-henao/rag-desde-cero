"""Ejercicio 6.2 · ¿Qué documentos hay que (re)indexar?

Re-indexar todo cada vez es lento (calcular embeddings es lo más caro de la ingesta).
La ingesta incremental guarda una huella (hash) de cada documento y, la próxima vez,
solo procesa los documentos NUEVOS o CAMBIADOS.

Tu tarea tiene dos funciones:

1) hash_contenido(texto) -> str
   Devuelve el hash SHA-256 del texto codificado en UTF-8, en hexadecimal (64 caracteres).
   Usa el módulo estándar `hashlib`.

2) documentos_nuevos_o_cambiados(hashes_guardados, documentos) -> list[dict]
   - hashes_guardados: {fuente: hash} de lo que ya está indexado. Ej.: {"menu.md": "9f2c..."}
   - documentos: [{"fuente": "menu.md", "texto": "..."}, ...]
   Devuelve SOLO los documentos que hay que indexar:
     · nuevos: su "fuente" no está en hashes_guardados
     · cambiados: su "fuente" está, pero el hash de su texto es distinto
   Cada documento devuelto es una COPIA del original con una clave extra "hash" (su hash_contenido).
   Mantén el orden original y NO modifiques los diccionarios que recibes.

Ejemplo:
    >>> guardados = {"menu.md": hash_contenido("Café Aurora: $3.900")}
    >>> docs = [{"fuente": "menu.md", "texto": "Café Aurora: $3.900"},      # sin cambios
    ...         {"fuente": "faq.md", "texto": "Wifi: Nebula-Clientes"}]     # nuevo
    >>> [d["fuente"] for d in documentos_nuevos_o_cambiados(guardados, docs)]
    ['faq.md']

Corrige con:  uv run curso ejercicio 6.2
"""
import hashlib  # noqa: F401  (lo necesitarás)


def hash_contenido(texto: str) -> str:
    """Hash SHA-256 (hexadecimal) del texto en UTF-8."""
    raise NotImplementedError("TODO: calcula el hash SHA-256 del texto")


def documentos_nuevos_o_cambiados(hashes_guardados: dict[str, str], documentos: list[dict]) -> list[dict]:
    """Devuelve copias (con clave "hash") de los documentos nuevos o cambiados, en el orden original."""
    raise NotImplementedError("TODO: compara hashes y devuelve solo lo nuevo o cambiado")


if __name__ == "__main__":
    guardados = {"menu.md": hash_contenido("Café Aurora: $3.900")}
    docs = [
        {"fuente": "menu.md", "texto": "Café Aurora: $3.900"},
        {"fuente": "faq.md", "texto": "Wifi: Nebula-Clientes"},
    ]
    print([d["fuente"] for d in documentos_nuevos_o_cambiados(guardados, docs)])
