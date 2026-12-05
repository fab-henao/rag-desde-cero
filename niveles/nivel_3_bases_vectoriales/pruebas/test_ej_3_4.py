"""Pruebas del ejercicio 3.4 · Buscador semántico de la FAQ (necesita Ollama y Qdrant)."""
from qdrant_client import QdrantClient

from comun import embed
from comun.config import QDRANT_URL

REQUIERE = ["ollama", "qdrant"]
COLECCION = "n3_ejercicio_faq"

_indexados: set[int] = set()


def _asegurar_indice(m):
    """Indexa una sola vez por módulo del alumno (así las pruebas no repiten trabajo)."""
    if id(m) not in _indexados:
        m.indexar_faq(COLECCION)
        _indexados.add(id(m))


def test_indexa_las_8_preguntas_con_vectores_del_modelo(m):
    n = m.indexar_faq(COLECCION)
    _indexados.add(id(m))
    assert n == 8, f"La FAQ tiene 8 preguntas: indexar_faq debe devolver 8 (devolvió {n})."
    cliente = QdrantClient(url=QDRANT_URL)
    assert cliente.count(COLECCION).count == 8, (
        "En la colección deben quedar exactamente 8 puntos. ¿Recreas la colección antes de insertar?"
    )
    tamano = cliente.get_collection(COLECCION).config.params.vectors.size
    esperado = embed("hola").shape[1]
    assert tamano == esperado, f"El tamaño de los vectores debe ser el del modelo ({esperado}), no {tamano}."
    punto = cliente.retrieve(COLECCION, ids=[1])[0]
    assert {"pregunta", "respuesta", "texto"} <= set(punto.payload), (
        f"El payload debe tener 'pregunta', 'respuesta' y 'texto'. Tiene: {sorted(punto.payload)}"
    )


def test_encuentra_mascotas_aunque_digas_perro(m):
    _asegurar_indice(m)
    r = m.buscar_faq("¿Puedo llevar a mi perro?", k=1, coleccion=COLECCION)
    assert len(r) == 1, f"Con k=1 debes devolver 1 resultado (devolviste {len(r)})."
    assert "mascota" in r[0]["pregunta"].lower(), (
        f"Para '¿Puedo llevar a mi perro?' esperaba la pregunta de mascotas, obtuve {r[0].get('pregunta')!r}."
    )


def test_encuentra_el_wifi_sin_decir_wifi(m):
    _asegurar_indice(m)
    r = m.buscar_faq("¿Dónde encuentro la contraseña de internet?", k=1, coleccion=COLECCION)
    assert r and "wifi" in r[0]["pregunta"].lower(), (
        f"Para 'contraseña de internet' esperaba la pregunta del wifi, obtuve {r[0].get('pregunta') if r else r!r}."
    )


def test_encuentra_medios_de_pago_y_eventos(m):
    _asegurar_indice(m)
    r = m.buscar_faq("¿Puedo pagar con tarjeta?", k=1, coleccion=COLECCION)
    assert r and "pago" in r[0]["pregunta"].lower(), (
        f"Para '¿Puedo pagar con tarjeta?' esperaba la pregunta de medios de pago, obtuve {r[0].get('pregunta') if r else r!r}."
    )
    r = m.buscar_faq("Quiero ver estrellas con telescopio", k=1, coleccion=COLECCION)
    assert r and "telescopio" in r[0]["respuesta"].lower(), (
        "Para 'ver estrellas con telescopio' esperaba la ficha de eventos (Noche de Estrellas). "
        f"Obtuve {r[0].get('pregunta') if r else r!r}."
    )


def test_devuelve_k_resultados_ordenados_con_score(m):
    _asegurar_indice(m)
    r = m.buscar_faq("¿Hay enchufes para cargar el notebook?", k=3, coleccion=COLECCION)
    assert len(r) == 3, f"Con k=3 debes devolver 3 resultados (devolviste {len(r)})."
    assert all("score" in x and "pregunta" in x for x in r), "Cada resultado debe tener el payload y la clave 'score'."
    scores = [x["score"] for x in r]
    assert scores == sorted(scores, reverse=True), f"Los resultados deben ir de mayor a menor score: {scores}"
    assert "computador" in r[0]["pregunta"].lower(), (
        f"Para 'enchufes para el notebook' esperaba '¿Se puede trabajar con el computador?', obtuve {r[0]['pregunta']!r}."
    )
