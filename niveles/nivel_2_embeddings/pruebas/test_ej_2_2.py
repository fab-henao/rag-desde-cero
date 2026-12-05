"""Pruebas del ejercicio 2.2 (no necesitan servicios)."""
import numpy as np

REQUIERE = []


def test_distancia_euclidiana(m):
    assert abs(m.distancia_euclidiana([0, 0], [3, 4]) - 5.0) < 1e-6, "La distancia de [0,0] a [3,4] debería ser 5"
    assert abs(m.distancia_euclidiana([1, 1], [1, 1])) < 1e-6, "La distancia de un vector a sí mismo debería ser 0"
    d1 = m.distancia_euclidiana([1, 5, -2], [4, 1, 0])
    d2 = m.distancia_euclidiana([4, 1, 0], [1, 5, -2])
    assert abs(d1 - d2) < 1e-6, "La distancia debe ser simétrica: d(a, b) = d(b, a). ¿Elevas al cuadrado las diferencias?"
    assert abs(d1 - np.sqrt(29)) < 1e-6, "distancia([1,5,-2], [4,1,0]) debería ser raíz de 29 (9 + 16 + 4)"


def test_normalizar_mide_uno_y_apunta_igual(m):
    r = np.asarray(m.normalizar([3, 4]), dtype=float)
    assert np.allclose(r, [0.6, 0.8]), "normalizar([3, 4]) debería dar [0.6, 0.8] (cada componente dividida por 5)"
    rng = np.random.default_rng(3)
    v = rng.normal(size=1024) * 7
    vn = np.asarray(m.normalizar(v), dtype=float)
    assert abs(np.linalg.norm(vn) - 1.0) < 1e-6, "Un vector normalizado debe medir exactamente 1"
    cos = float(np.dot(v, vn) / (np.linalg.norm(v) * np.linalg.norm(vn)))
    assert abs(cos - 1.0) < 1e-6, "Normalizar no debe cambiar la dirección del vector, solo su largo"


def test_normalizar_no_modifica_el_original(m):
    original = np.array([3.0, 4.0])
    m.normalizar(original)
    assert np.allclose(original, [3.0, 4.0]), "normalizar no debe modificar el vector que recibe (evita operaciones como v /= ...)"


def test_normalizar_vector_cero_lanza_value_error(m):
    try:
        m.normalizar([0, 0, 0])
    except ValueError:
        pass
    else:
        raise AssertionError("Un vector de largo 0 no se puede normalizar: lanza ValueError")


def test_comparar_metricas_equivalencias(m):
    r = m.comparar_metricas([1, 0], [0, 1])
    claves = {"coseno", "punto_normalizados", "euclidiana_normalizados"}
    assert isinstance(r, dict) and claves <= set(r), \
        "Debes devolver un diccionario con las claves 'coseno', 'punto_normalizados' y 'euclidiana_normalizados'"
    assert abs(r["coseno"]) < 1e-6 and abs(r["punto_normalizados"]) < 1e-6, \
        "[1,0] y [0,1] son perpendiculares: coseno y producto punto deberían ser 0"
    assert abs(r["euclidiana_normalizados"] - np.sqrt(2)) < 1e-6, "La distancia entre [1,0] y [0,1] es raíz de 2"

    rng = np.random.default_rng(11)
    for _ in range(5):
        a, b = rng.normal(size=50) * 3, rng.normal(size=50)
        r = m.comparar_metricas(a, b)
        esperado = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        assert abs(r["coseno"] - esperado) < 1e-6, "El 'coseno' no es correcto: usa los vectores originales y divide por sus normas"
        assert abs(r["coseno"] - r["punto_normalizados"]) < 1e-6, \
            "Con vectores normalizados, el producto punto debería ser igual al coseno"
        assert abs(r["euclidiana_normalizados"] ** 2 - (2 - 2 * r["coseno"])) < 1e-6, \
            "Con vectores normalizados debería cumplirse distancia² = 2 - 2·coseno. ¿Mediste la distancia entre los vectores NORMALIZADOS?"
        assert all(isinstance(r[k], float) for k in claves), "Los tres valores deben ser float de Python (usa float(...))"
