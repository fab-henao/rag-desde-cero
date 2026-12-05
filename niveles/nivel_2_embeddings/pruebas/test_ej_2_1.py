"""Pruebas del ejercicio 2.1 (no necesitan servicios)."""
import numpy as np

REQUIERE = []


def test_norma_de_vectores_conocidos(m):
    assert abs(m.norma([3, 4]) - 5.0) < 1e-6, "norma([3, 4]) debería ser 5 (Pitágoras: raíz de 9 + 16)"
    assert abs(m.norma([1, 2, 2]) - 3.0) < 1e-6, "norma([1, 2, 2]) debería ser 3: ¿sumas TODAS las componentes al cuadrado?"
    assert abs(m.norma([-3, -4]) - 5.0) < 1e-6, "Con componentes negativas el largo sigue siendo positivo: ¿elevaste al cuadrado?"
    assert isinstance(m.norma(np.array([3, 4])), float), "norma debe devolver un float de Python (usa float(...))"


def test_coseno_casos_geometricos(m):
    assert abs(m.similitud_coseno([1, 2], [2, 4]) - 1.0) < 1e-6, "Misma dirección (uno es el doble del otro) debería dar 1"
    assert abs(m.similitud_coseno([1, 0], [0, 1]) - 0.0) < 1e-6, "Vectores perpendiculares deberían dar 0"
    assert abs(m.similitud_coseno([1, 1], [-1, -1]) + 1.0) < 1e-6, "Vectores opuestos deberían dar -1"
    assert abs(m.similitud_coseno([1, 2], [2, 1]) - 0.8) < 1e-6, "coseno([1,2], [2,1]) debería ser 0.8 (4 / 5)"


def test_coseno_no_depende_del_largo(m):
    a, b = [1.0, 3.0, -2.0], [2.0, 0.5, 1.0]
    base = m.similitud_coseno(a, b)
    escalado = m.similitud_coseno([10 * x for x in a], [0.1 * x for x in b])
    assert abs(base - escalado) < 1e-6, "El coseno solo mide el ángulo: multiplicar un vector por un número positivo no debería cambiarlo. ¿Divides por las dos normas?"


def test_coseno_en_1024_dimensiones(m):
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=1024), rng.normal(size=1024)
    esperado = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    obtenido = m.similitud_coseno(a, b)
    assert isinstance(obtenido, float), "similitud_coseno debe devolver un float de Python"
    assert abs(obtenido - esperado) < 1e-6, "Con vectores de 1024 dimensiones (como bge-m3) el resultado no coincide: revisa la fórmula"


def test_vector_cero_lanza_value_error(m):
    try:
        m.similitud_coseno([0, 0], [1, 2])
    except ValueError:
        pass
    else:
        raise AssertionError("Con un vector de largo 0 no se puede dividir: debes lanzar ValueError (raise ValueError(...))")
