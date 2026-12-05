"""Ejercicio 6.4 · El plan completo de una ingesta incremental

En el ejercicio 6.2 encontraste QUÉ documentos hay que indexar. Pero una ingesta segura necesita saber
también QUÉ HAY QUE BORRAR, y en qué momento:

  · CAMBIADOS → hay que BORRAR sus trozos viejos ANTES del upsert. Si no, cuando el documento se acorta,
                los trozos que sobran quedan "huérfanos" respondiendo con datos viejos (lección 3).
  · ELIMINADOS → estaban guardados en Qdrant pero ya no vienen en la carpeta: hay que borrarlos,
                 o la app seguirá citando un documento que ya no existe.

Tu tarea: plan_de_ingesta(hashes_guardados, documentos) -> dict con 4 listas:

    {
      "indexar":      [copias de los documentos NUEVOS o CAMBIADOS, con la clave extra "hash"],  # orden original
      "borrar_antes": ["fuente", ...]  # SOLO los CAMBIADOS (borrar sus trozos antes de indexar), orden original
      "eliminadas":   ["fuente", ...]  # guardadas que ya no aparecen en `documentos`, en orden alfabético
      "sin_cambios":  ["fuente", ...]  # mismo hash que el guardado, orden original
    }

- hashes_guardados: {fuente: hash} de lo que ya está en Qdrant.
- documentos: [{"fuente": "menu.md", "texto": "..."}, ...] (lo que hay ahora en la carpeta).
- Un documento NUEVO va en "indexar" pero NO en "borrar_antes" (no tiene nada viejo que borrar).
- No modifiques los diccionarios que recibes.

Ejemplo:
    >>> guardados = {"menu.md": hash_contenido("Aurora $3.900"), "viejo.md": hash_contenido("adiós")}
    >>> docs = [{"fuente": "menu.md", "texto": "Aurora $4.200"},   # cambiado
    ...         {"fuente": "faq.md", "texto": "Wifi gratis"}]      # nuevo
    >>> plan = plan_de_ingesta(guardados, docs)
    >>> [d["fuente"] for d in plan["indexar"]], plan["borrar_antes"], plan["eliminadas"], plan["sin_cambios"]
    (['menu.md', 'faq.md'], ['menu.md'], ['viejo.md'], [])

Corrige con:  uv run curso ejercicio 6.4
"""
import hashlib


def hash_contenido(texto: str) -> str:
    """(Ya hecha) Hash SHA-256 hexadecimal del texto en UTF-8, como en el ejercicio 6.2."""
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def plan_de_ingesta(hashes_guardados: dict[str, str], documentos: list[dict]) -> dict:
    """Clasifica los documentos y devuelve qué indexar, qué borrar antes, qué se eliminó y qué no cambió."""
    raise NotImplementedError("TODO: arma el plan con las 4 listas: indexar, borrar_antes, eliminadas, sin_cambios")


if __name__ == "__main__":
    guardados = {"menu.md": hash_contenido("Aurora $3.900"), "viejo.md": hash_contenido("adiós")}
    docs = [{"fuente": "menu.md", "texto": "Aurora $4.200"}, {"fuente": "faq.md", "texto": "Wifi gratis"}]
    plan = plan_de_ingesta(guardados, docs)
    print([d["fuente"] for d in plan["indexar"]], plan["borrar_antes"], plan["eliminadas"], plan["sin_cambios"])
