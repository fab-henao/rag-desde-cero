"""Pruebas del ejercicio 6.4 (no necesitan servicios)."""
import hashlib

REQUIERE = []

MENU = "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $3.900."
MENU_NUEVO = "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $4.200."
FAQ = 'La red se llama "Nebula-Clientes" y la clave viene impresa en el ticket de compra.'
HISTORIA = "Nébula Café fue fundada el 14 de marzo de 2019 en el Cerro Alegre de Valparaíso."
SOSTENIBILIDAD = "El café se tuesta en Quilpué."


def _sha(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _plan(m, guardados, docs):
    plan = m.plan_de_ingesta(guardados, docs)
    assert isinstance(plan, dict), "plan_de_ingesta debe devolver un diccionario."
    for clave in ("indexar", "borrar_antes", "eliminadas", "sin_cambios"):
        assert clave in plan, f"Al plan le falta la lista '{clave}'."
    return plan


def test_coleccion_vacia_todo_se_indexa_y_nada_se_borra(m):
    docs = [{"fuente": "menu.md", "texto": MENU}, {"fuente": "historia.md", "texto": HISTORIA}]
    plan = _plan(m, {}, docs)
    assert [d["fuente"] for d in plan["indexar"]] == ["menu.md", "historia.md"], (
        "Sin nada guardado, todos los documentos son nuevos (en el orden original)."
    )
    assert plan["borrar_antes"] == [], "Un documento NUEVO no tiene trozos viejos que borrar."
    assert plan["eliminadas"] == [] and plan["sin_cambios"] == [], "Con la colección vacía no hay eliminadas ni sin cambios."


def test_cambiado_se_borra_antes_y_se_reindexa(m):
    guardados = {"menu.md": _sha(MENU), "historia.md": _sha(HISTORIA)}
    docs = [{"fuente": "historia.md", "texto": HISTORIA}, {"fuente": "menu.md", "texto": MENU_NUEVO}]
    plan = _plan(m, guardados, docs)
    assert plan["borrar_antes"] == ["menu.md"], (
        "menu.md cambió: sus trozos viejos deben borrarse ANTES del upsert (si se acortó, quedarían huérfanos)."
    )
    assert [d["fuente"] for d in plan["indexar"]] == ["menu.md"], "Solo menu.md hay que volver a indexar."
    assert plan["sin_cambios"] == ["historia.md"], "historia.md tiene el mismo hash: va en 'sin_cambios'."


def test_detecta_fuentes_eliminadas_en_orden_alfabetico(m):
    guardados = {"sostenibilidad.md": _sha(SOSTENIBILIDAD), "menu.md": _sha(MENU), "antiguo.md": _sha("x")}
    docs = [{"fuente": "menu.md", "texto": MENU}]
    plan = _plan(m, guardados, docs)
    assert plan["eliminadas"] == ["antiguo.md", "sostenibilidad.md"], (
        "Las fuentes guardadas que ya no vienen en `documentos` son 'eliminadas' (ordénalas alfabéticamente)."
    )
    assert plan["indexar"] == [] and plan["borrar_antes"] == [], "Nada nuevo ni cambiado: no hay que indexar ni borrar antes."


def test_caso_mixto_completo(m):
    guardados = {"menu.md": _sha(MENU), "historia.md": _sha(HISTORIA), "sostenibilidad.md": _sha(SOSTENIBILIDAD)}
    docs = [
        {"fuente": "preguntas_frecuentes.md", "texto": FAQ},  # nuevo
        {"fuente": "historia.md", "texto": HISTORIA},          # sin cambios
        {"fuente": "menu.md", "texto": MENU_NUEVO},            # cambiado
    ]                                                          # sostenibilidad.md → eliminada
    plan = _plan(m, guardados, docs)
    assert [d["fuente"] for d in plan["indexar"]] == ["preguntas_frecuentes.md", "menu.md"], (
        "'indexar' lleva nuevos y cambiados, en el orden original."
    )
    assert plan["borrar_antes"] == ["menu.md"], "Solo los CAMBIADOS van en 'borrar_antes' (no los nuevos)."
    assert plan["eliminadas"] == ["sostenibilidad.md"], "sostenibilidad.md ya no está en la carpeta: es eliminada."
    assert plan["sin_cambios"] == ["historia.md"], "historia.md no cambió."


def test_copias_con_hash_sin_modificar_originales(m):
    original = {"fuente": "menu.md", "texto": MENU_NUEVO}
    plan = _plan(m, {"menu.md": _sha(MENU)}, [original])
    assert len(plan["indexar"]) == 1 and plan["indexar"][0].get("hash") == _sha(MENU_NUEVO), (
        "Cada documento de 'indexar' lleva la clave 'hash' con el hash de SU texto."
    )
    assert plan["indexar"][0]["texto"] == MENU_NUEVO, "Conserva 'fuente' y 'texto' en la copia."
    assert "hash" not in original, "No modifiques el diccionario original: usa una copia ({**doc, 'hash': ...})."
