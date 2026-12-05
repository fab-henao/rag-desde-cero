"""Pruebas del ejercicio 1.3 (usan el LLM local: necesitan Ollama)."""
import re

from comun.config import DIR_DOCUMENTOS

REQUIERE = ["ollama"]


def test_precio_del_cafe_aurora_con_el_menu(m):
    r = m.responder_con_documento("¿Cuánto cuesta el Café Aurora?", DIR_DOCUMENTOS / "menu.md")
    assert isinstance(r, str) and r.strip(), "Debe devolver el texto de la respuesta (un str no vacío)."
    assert re.search(r"3[.,\s]?900", r), (
        f"El menú dice que el Café Aurora cuesta $3.900, pero la respuesta fue: {r[:200]!r}. "
        "¿Estás pegando el documento como CONTEXTO en el mensaje del usuario?"
    )


def test_acepta_la_ruta_como_texto(m):
    ruta = str(DIR_DOCUMENTOS / "maquina_vesta_3000.md")
    r = m.responder_con_documento("¿Qué código de cliente hay que indicar al llamar al servicio técnico?", ruta)
    # Aceptamos "NB-2207", "NB 2207", "NB2207" o con un guion tipográfico (‑ – —).
    assert re.search(r"NB\s*[-‐‑–—]?\s*2207", r.upper()), (
        f"El manual dice que el código de cliente es NB-2207, pero la respuesta fue: {r[:200]!r}. "
        "Recuerda que `ruta_doc` puede llegar como str: conviértelo con Path(...)."
    )


def test_usa_el_documento_que_le_pasan(m):
    r = m.responder_con_documento("¿En qué app interna se solicitan los cambios de turno?",
                                  DIR_DOCUMENTOS / "politicas_empleados.md")
    assert "constelaci" in r.lower(), (
        f"El manual del equipo dice que se piden en la app 'Constelación', pero la respuesta fue: {r[:200]!r}. "
        "¿Lees el archivo que llega en `ruta_doc` (y no uno fijo)?"
    )
