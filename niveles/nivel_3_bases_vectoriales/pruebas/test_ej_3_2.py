"""Pruebas del ejercicio 3.2 · MiniBaseVectorial (no necesita servicios)."""
import math

REQUIERE = []

# Vectores inventados de 3 dimensiones: [intensidad, leche, frío]
BEBIDAS = ["Espresso", "Latte", "Eclipse", "Café Aurora"]
VECTORES = [
    [0.9, 0.0, 0.0],   # Espresso: intenso, sin leche, caliente
    [0.3, 0.9, 0.0],   # Latte: suave y con mucha leche
    [0.6, 0.0, 0.9],   # Eclipse: cold brew con tónica, frío
    [0.5, 0.7, 0.0],   # Café Aurora: espresso con leche de avena
]


def _nueva(m):
    base = m.MiniBaseVectorial()
    base.agregar(BEBIDAS, VECTORES)
    return base


def test_agregar_varias_veces_y_contar(m):
    base = m.MiniBaseVectorial()
    assert len(base) == 0, "Una base recién creada debe tener len 0."
    base.agregar(BEBIDAS[:3], VECTORES[:3])
    assert len(base) == 3, f"Después de agregar 3 textos, len debería ser 3 (es {len(base)})."
    base.agregar(BEBIDAS[3:], VECTORES[3:])
    assert len(base) == 4, (
        f"Después de agregar 1 texto más, len debería ser 4 (es {len(base)}). "
        "¿Estás reemplazando lo anterior en vez de sumarlo?"
    )


def test_el_mas_parecido_va_primero(m):
    base = _nueva(m)
    r = base.buscar([0.1, 0.0, 1.0], k=1)  # "algo frío"
    assert len(r) == 1, f"Con k=1 debes devolver 1 resultado (devolviste {len(r)})."
    texto, sim = r[0]
    assert texto == "Eclipse", f"Para un vector 'frío' lo más parecido es Eclipse, no {texto!r}."
    esperado = (0.06 + 0.9) / (math.sqrt(0.36 + 0.81) * math.sqrt(0.01 + 1.0))
    assert abs(sim - esperado) < 1e-3, f"La similitud coseno con Eclipse debería ser ~{esperado:.3f}, no {sim:.3f}."


def test_usa_similitud_coseno_y_no_producto_punto(m):
    base = m.MiniBaseVectorial()
    base.agregar(["largo pero torcido", "corto pero alineado"], [[10.0, 10.0], [1.0, 0.1]])
    r = base.buscar([1.0, 0.0], k=2)
    assert r[0][0] == "corto pero alineado", (
        "Con producto punto ganaría el vector largo, pero con similitud COSENO gana el que apunta en la misma "
        "dirección. ¿Normalizaste los vectores guardados y la consulta?"
    )
    assert abs(r[0][1] - 1.0 / math.sqrt(1.01)) < 1e-3, f"La similitud debería ser ~0.995, no {r[0][1]:.3f}."
    assert abs(r[1][1] - 1 / math.sqrt(2)) < 1e-3, f"La segunda similitud debería ser ~0.707, no {r[1][1]:.3f}."


def test_orden_descendente_y_k(m):
    base = _nueva(m)
    r = base.buscar([0.4, 0.8, 0.0], k=3)  # "con leche"
    assert len(r) == 3, f"Con k=3 debes devolver 3 resultados (devolviste {len(r)})."
    sims = [s for _, s in r]
    assert sims == sorted(sims, reverse=True), f"Las similitudes deben ir de mayor a menor: {sims}"
    assert [t for t, _ in r][:2] == ["Latte", "Café Aurora"], (
        f"Para 'con leche' esperaba Latte y luego Café Aurora, obtuve {[t for t, _ in r]}."
    )


def test_k_mayor_que_el_tamano_y_base_vacia(m):
    vacia = m.MiniBaseVectorial()
    assert list(vacia.buscar([1.0, 0.0, 0.0], k=3)) == [], "Buscar en una base vacía debe devolver []."
    base = _nueva(m)
    r = base.buscar([1.0, 0.0, 0.0], k=10)
    assert len(r) == 4, f"Si k (10) es mayor que la cantidad guardada (4), devuelve todos: devolviste {len(r)}."


def test_error_si_no_coinciden_las_cantidades(m):
    base = m.MiniBaseVectorial()
    try:
        base.agregar(["uno", "dos", "tres"], [[1.0, 0.0], [0.0, 1.0]])
    except ValueError:
        return
    raise AssertionError("Si hay 3 textos y 2 vectores, agregar debe lanzar ValueError.")
