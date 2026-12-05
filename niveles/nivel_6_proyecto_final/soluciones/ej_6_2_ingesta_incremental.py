"""Ejercicio 6.2 · SOLUCIÓN de referencia: ¿qué documentos hay que (re)indexar?"""
import hashlib


def hash_contenido(texto: str) -> str:
    """Hash SHA-256 (hexadecimal) del texto en UTF-8."""
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def documentos_nuevos_o_cambiados(hashes_guardados: dict[str, str], documentos: list[dict]) -> list[dict]:
    """Devuelve copias (con clave "hash") de los documentos nuevos o cambiados, en el orden original."""
    resultado = []
    for doc in documentos:
        h = hash_contenido(doc["texto"])
        if hashes_guardados.get(doc["fuente"]) != h:  # None (nuevo) o distinto (cambiado)
            resultado.append({**doc, "hash": h})
    return resultado


if __name__ == "__main__":
    guardados = {"menu.md": hash_contenido("Café Aurora: $3.900")}
    docs = [
        {"fuente": "menu.md", "texto": "Café Aurora: $3.900"},
        {"fuente": "faq.md", "texto": "Wifi: Nebula-Clientes"},
    ]
    print([d["fuente"] for d in documentos_nuevos_o_cambiados(guardados, docs)])
