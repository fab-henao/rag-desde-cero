"""Pruebas del ejercicio 4.1 · trocear_fijo."""
from comun.config import DIR_DOCUMENTOS

REQUIERE = []

MANUAL = (DIR_DOCUMENTOS / "maquina_vesta_3000.md").read_text(encoding="utf-8")
PALABRAS = MANUAL.split()


def _es_subsecuencia_contigua(trozo: str, palabras: list[str]) -> bool:
    p = trozo.split()
    return any(palabras[i : i + len(p)] == p for i in range(len(palabras) - len(p) + 1))


def test_casos_de_borde_texto_vacio_y_corto(m):
    assert m.trocear_fijo("", 50, 10) == [], "Un texto vacío debe dar una lista vacía []."
    assert m.trocear_fijo("   \n\n  ", 50, 10) == [], "Un texto con solo espacios/saltos debe dar []."
    r = m.trocear_fijo("Hola   mundo\ncafetero", 50, 10)
    assert r == ["Hola mundo cafetero"], (
        f"Un texto más corto que `tamano` debe quedar en UN trozo, con las palabras unidas por un "
        f"solo espacio. Obtuve {r!r}."
    )


def test_ejemplos_del_enunciado(m):
    r = m.trocear_fijo("uno dos tres cuatro cinco seis", tamano=10, solapamiento=0)
    assert r == ["uno dos", "tres", "cuatro", "cinco seis"], (
        f"Sin solapamiento esperaba ['uno dos', 'tres', 'cuatro', 'cinco seis'] y obtuve {r!r}. "
        "Recuerda: el largo cuenta los espacios entre palabras."
    )
    r = m.trocear_fijo("uno dos tres cuatro cinco seis", tamano=10, solapamiento=4)
    assert r == ["uno dos", "dos tres", "cuatro", "cinco seis"], (
        f"Con solapamiento=4 esperaba ['uno dos', 'dos tres', 'cuatro', 'cinco seis'] y obtuve {r!r}. "
        "Revisa la regla 4: si con la cola la palabra nueva no cabe, se recorta la cola."
    )


def test_ningun_trozo_supera_el_tamano_ni_parte_palabras(m):
    trozos = m.trocear_fijo(MANUAL, tamano=120, solapamiento=30)
    assert len(trozos) > 5, "Con el manual de la Vesta y tamano=120 deberían salir bastantes trozos."
    for t in trozos:
        assert len(t) <= 120, f"Este trozo mide {len(t)} caracteres (> 120): {t!r}"
        assert _es_subsecuencia_contigua(t, PALABRAS), (
            f"Este trozo no está formado por palabras completas y consecutivas del texto: {t!r}"
        )


def test_sin_solapamiento_no_se_pierde_ni_repite_nada(m):
    trozos = m.trocear_fijo(MANUAL, tamano=200, solapamiento=0)
    assert " ".join(trozos) == " ".join(PALABRAS), (
        "Con solapamiento=0, al unir todos los trozos con un espacio debe salir el texto completo "
        "(sin palabras perdidas ni repetidas)."
    )


def test_con_solapamiento_los_trozos_comparten_el_borde(m):
    trozos = m.trocear_fijo(MANUAL, tamano=150, solapamiento=40)
    reconstruido = trozos[0].split()
    for anterior, siguiente in zip(trozos, trozos[1:]):
        a, s = anterior.split(), siguiente.split()
        comun_palabras = max((k for k in range(1, len(a)) if a[-k:] == s[:k]), default=0)
        assert comun_palabras >= 1, (
            f"Con solapamiento=40 el trozo siguiente debería empezar repitiendo el final del anterior.\n"
            f"anterior: {anterior!r}\nsiguiente: {siguiente!r}"
        )
        assert len(" ".join(s[:comun_palabras])) <= 40, "La parte repetida no debe superar `solapamiento` caracteres."
        reconstruido += s[comun_palabras:]
    assert reconstruido == PALABRAS, "Si quitas lo repetido entre trozos, debe quedar el texto completo y en orden."


def test_parametros_invalidos_y_palabra_gigante(m):
    for tamano, solap in [(0, 0), (-5, 0), (10, -1), (10, 10), (10, 15)]:
        try:
            m.trocear_fijo("uno dos tres", tamano, solap)
        except ValueError:
            continue
        raise AssertionError(f"trocear_fijo(..., tamano={tamano}, solapamiento={solap}) debería lanzar ValueError.")
    r = m.trocear_fijo("a supercalifragilistico b", tamano=10, solapamiento=0)
    assert r == ["a", "supercalifragilistico", "b"], (
        f"Una palabra más larga que `tamano` va sola en su trozo (sin cortarla). Obtuve {r!r}."
    )
