"""Pruebas del ejercicio 4.2 · trocear_por_parrafos."""
import re

from comun.config import DIR_DOCUMENTOS

REQUIERE = []

MENU = (DIR_DOCUMENTOS / "menu.md").read_text(encoding="utf-8")
PARRAFOS_MENU = [p.strip() for p in re.split(r"\n\s*\n", MENU) if p.strip()]


def test_ejemplo_del_enunciado(m):
    texto = "Primer párrafo.\n\nSegundo párrafo.\n\n\nTercero, un poco más largo."
    r = m.trocear_por_parrafos(texto, tamano_max=40)
    assert r == ["Primer párrafo.\n\nSegundo párrafo.", "Tercero, un poco más largo."], (
        f"Obtuve {r!r}. Los dos primeros párrafos caben juntos (15 + 2 + 16 = 33 <= 40) y van "
        "separados por '\\n\\n'; el tercero ya no cabe y empieza un trozo nuevo."
    )


def test_texto_vacio_lineas_en_blanco_con_espacios_y_valueerror(m):
    assert m.trocear_por_parrafos("", 100) == [], "Un texto vacío debe dar []."
    assert m.trocear_por_parrafos("  \n \n\n ", 100) == [], "Un texto con solo espacios y saltos debe dar []."
    r = m.trocear_por_parrafos("  Uno.  \n   \n\n\nDos.\n", 100)
    assert r == ["Uno.\n\nDos."], (
        f"Obtuve {r!r}. Una línea en blanco puede tener espacios, y cada párrafo se limpia con strip()."
    )
    for malo in (0, -10):
        try:
            m.trocear_por_parrafos("Hola.", malo)
        except ValueError:
            continue
        raise AssertionError(f"trocear_por_parrafos(texto, {malo}) debería lanzar ValueError.")


def test_menu_trozos_dentro_del_limite_y_parrafos_completos(m):
    trozos = m.trocear_por_parrafos(MENU, tamano_max=450)
    assert 3 <= len(trozos) < len(PARRAFOS_MENU), (
        f"Con menu.md y tamano_max=450 salieron {len(trozos)} trozos; deberían ser menos que "
        f"los {len(PARRAFOS_MENU)} párrafos (porque se agrupan) y más de 2."
    )
    for t in trozos:
        assert len(t) <= 450, f"Este trozo mide {len(t)} caracteres (> 450): {t[:80]!r}..."
    parrafos_en_trozos = [p for t in trozos for p in t.split("\n\n")]
    assert parrafos_en_trozos == PARRAFOS_MENU, (
        "Al separar tus trozos por '\\n\\n' deberían aparecer exactamente los párrafos originales, "
        "completos y en el mismo orden (ninguno partido, perdido ni repetido)."
    )


def test_agrupa_al_maximo_sin_pasarse(m):
    trozos = m.trocear_por_parrafos(MENU, tamano_max=450)
    for t, siguiente in zip(trozos, trozos[1:]):
        primero_del_siguiente = siguiente.split("\n\n")[0]
        assert len(t) + 2 + len(primero_del_siguiente) > 450, (
            "Un trozo se cerró aunque el párrafo siguiente todavía cabía en él. "
            "Solo debes cerrar el trozo cuando el párrafo nuevo NO cabe."
        )


def test_parrafo_demasiado_largo_se_corta_en_pedazos_propios(m):
    largo = (
        "Al cierre de cada día se hace un retrolavado de ambos grupos con una cucharadita de "
        "detergente para cafeteras, en 5 ciclos de 10 segundos. La lanza de vapor se purga y se "
        "limpia con un paño húmedo después de cada uso."
    )
    texto = f"Intro corta.\n\n{largo}\n\nFinal."
    trozos = m.trocear_por_parrafos(texto, tamano_max=60)
    assert trozos[0] == "Intro corta.", (
        f"El primer trozo debería ser 'Intro corta.' (se cierra antes de cortar el párrafo largo). Obtuve {trozos[0]!r}."
    )
    assert trozos[-1] == "Final.", f"El último trozo debería ser 'Final.'. Obtuve {trozos[-1]!r}."
    pedazos = trozos[1:-1]
    assert len(pedazos) >= 3, "El párrafo largo (más de 200 caracteres) debería quedar en varios pedazos con tamano_max=60."
    assert all(len(p) <= 60 for p in pedazos), "Cada pedazo del párrafo largo debe medir como máximo 60 caracteres."
    assert " ".join(pedazos).split() == largo.split(), (
        "Los pedazos del párrafo largo deben contener todas sus palabras, completas y en orden. "
        "Usa cortar_en_palabras(parrafo, tamano_max)."
    )
