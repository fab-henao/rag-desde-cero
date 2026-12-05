"""Pruebas del ejercicio 6.2 (no necesitan servicios)."""
import hashlib

REQUIERE = []

MENU = "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $3.900."
MENU_NUEVO = "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $4.200."
FAQ = 'La red se llama "Nebula-Clientes" y la clave viene impresa en el ticket de compra.'
HISTORIA = "Nébula Café fue fundada el 14 de marzo de 2019 en el Cerro Alegre de Valparaíso."


def _sha(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def test_hash_es_sha256_hexadecimal(m):
    h = m.hash_contenido(MENU)
    assert isinstance(h, str) and len(h) == 64, (
        "El hash debe ser un texto de 64 caracteres hexadecimales (usa .hexdigest() de SHA-256)."
    )
    assert h == m.hash_contenido(MENU), "El mismo texto debe dar siempre el mismo hash."
    assert h != m.hash_contenido(MENU_NUEVO), "Textos distintos deben dar hashes distintos."
    assert h == _sha(MENU), "Usa hashlib.sha256 sobre el texto codificado en UTF-8."


def test_sin_hashes_guardados_todo_es_nuevo(m):
    docs = [{"fuente": "menu.md", "texto": MENU}, {"fuente": "historia.md", "texto": HISTORIA}]
    r = m.documentos_nuevos_o_cambiados({}, docs)
    assert [d["fuente"] for d in r] == ["menu.md", "historia.md"], (
        "Si no hay nada guardado, todos los documentos son nuevos (y en el mismo orden)."
    )


def test_documento_sin_cambios_no_se_reindexa(m):
    guardados = {"menu.md": _sha(MENU), "historia.md": _sha(HISTORIA)}
    docs = [{"fuente": "menu.md", "texto": MENU}, {"fuente": "historia.md", "texto": HISTORIA}]
    r = m.documentos_nuevos_o_cambiados(guardados, docs)
    assert r == [], "Si el hash coincide con el guardado, el documento NO se debe devolver."


def test_detecta_nuevos_y_cambiados_en_orden(m):
    guardados = {"menu.md": _sha(MENU), "historia.md": _sha(HISTORIA)}
    docs = [
        {"fuente": "historia.md", "texto": HISTORIA},          # sin cambios
        {"fuente": "preguntas_frecuentes.md", "texto": FAQ},   # nuevo
        {"fuente": "menu.md", "texto": MENU_NUEVO},            # cambiado ($3.900 → $4.200)
    ]
    r = m.documentos_nuevos_o_cambiados(guardados, docs)
    fuentes = [d["fuente"] for d in r]
    assert "historia.md" not in fuentes, "historia.md no cambió: no debe estar en el resultado."
    assert "preguntas_frecuentes.md" in fuentes, "Un documento cuya fuente no está guardada es NUEVO."
    assert "menu.md" in fuentes, "menu.md cambió de texto (otro hash): debe re-indexarse."
    assert fuentes == ["preguntas_frecuentes.md", "menu.md"], "Mantén el orden original de los documentos."


def test_devuelve_copias_con_hash(m):
    original = {"fuente": "menu.md", "texto": MENU_NUEVO}
    docs = [original]
    r = m.documentos_nuevos_o_cambiados({"menu.md": _sha(MENU)}, docs)
    assert len(r) == 1 and r[0].get("hash") == _sha(MENU_NUEVO), (
        "Cada documento devuelto debe llevar la clave 'hash' con el hash de SU texto."
    )
    assert r[0]["texto"] == MENU_NUEVO and r[0]["fuente"] == "menu.md", "Conserva 'fuente' y 'texto'."
    assert "hash" not in original, "No modifiques el diccionario original: devuelve una copia ({**doc, 'hash': ...})."
