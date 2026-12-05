"""Ejercicio 6.4 · SOLUCIÓN de referencia: el plan completo de una ingesta incremental."""
import hashlib


def hash_contenido(texto: str) -> str:
    """(Ya hecha) Hash SHA-256 hexadecimal del texto en UTF-8, como en el ejercicio 6.2."""
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def plan_de_ingesta(hashes_guardados: dict[str, str], documentos: list[dict]) -> dict:
    """Clasifica los documentos y devuelve qué indexar, qué borrar antes, qué se eliminó y qué no cambió."""
    plan = {"indexar": [], "borrar_antes": [], "eliminadas": [], "sin_cambios": []}
    for doc in documentos:
        h = hash_contenido(doc["texto"])
        guardado = hashes_guardados.get(doc["fuente"])
        if guardado == h:
            plan["sin_cambios"].append(doc["fuente"])
            continue
        if guardado is not None:  # existía con otro hash → cambiado: borrar sus trozos viejos primero
            plan["borrar_antes"].append(doc["fuente"])
        plan["indexar"].append({**doc, "hash": h})
    presentes = {d["fuente"] for d in documentos}
    plan["eliminadas"] = sorted(f for f in hashes_guardados if f not in presentes)
    return plan


if __name__ == "__main__":
    guardados = {"menu.md": hash_contenido("Aurora $3.900"), "viejo.md": hash_contenido("adiós")}
    docs = [{"fuente": "menu.md", "texto": "Aurora $4.200"}, {"fuente": "faq.md", "texto": "Wifi gratis"}]
    plan = plan_de_ingesta(guardados, docs)
    print([d["fuente"] for d in plan["indexar"]], plan["borrar_antes"], plan["eliminadas"], plan["sin_cambios"])
