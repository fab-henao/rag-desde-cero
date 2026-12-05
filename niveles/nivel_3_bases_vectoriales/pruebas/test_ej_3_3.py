"""Pruebas del ejercicio 3.3 · Qdrant con vectores inventados (necesita Qdrant)."""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct

from comun.config import QDRANT_URL

REQUIERE = ["qdrant"]
COLECCION = "n3_ejercicio_3_3"

# Vectores inventados: [intensidad, leche, dulzor, frío]. Precios reales de la carta de Nébula Café.
PRODUCTOS = [
    {"id": 1, "vector": [0.9, 0.0, 0.1, 0.0], "nombre": "Espresso", "categoria": "clasico", "precio": 1800},
    {"id": 2, "vector": [0.3, 0.9, 0.2, 0.0], "nombre": "Latte", "categoria": "clasico", "precio": 3000},
    {"id": 3, "vector": [0.4, 0.8, 0.2, 0.0], "nombre": "Capuccino", "categoria": "clasico", "precio": 2900},
    {"id": 4, "vector": [0.5, 0.7, 0.6, 0.0], "nombre": "Café Aurora", "categoria": "autor", "precio": 3900},
    {"id": 5, "vector": [0.6, 0.0, 0.2, 0.9], "nombre": "Eclipse", "categoria": "autor", "precio": 3600},
    {"id": 6, "vector": [0.2, 0.8, 0.8, 0.0], "nombre": "Polvo de Estrellas", "categoria": "autor", "precio": 3700},
    {"id": 7, "vector": [1.0, 0.0, 0.3, 0.0], "nombre": "Agujero Negro", "categoria": "autor", "precio": 3200},
    {"id": 8, "vector": [0.1, 0.7, 0.9, 0.0], "nombre": "Chocolate caliente", "categoria": "sin_cafeina", "precio": 2800},
]


def _cliente() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def _preparar(m) -> QdrantClient:
    cliente = _cliente()
    m.crear_coleccion(cliente, COLECCION)
    m.insertar_productos(cliente, COLECCION, [dict(p) for p in PRODUCTOS])
    return cliente


def test_crea_la_coleccion_con_4_dimensiones_y_coseno(m):
    cliente = _cliente()
    m.crear_coleccion(cliente, COLECCION)
    assert cliente.collection_exists(COLECCION), f"Después de crear_coleccion debería existir '{COLECCION}'."
    params = cliente.get_collection(COLECCION).config.params.vectors
    assert params.size == 4, f"La colección debe tener vectores de 4 dimensiones (tiene {params.size})."
    assert params.distance == Distance.COSINE, f"La métrica debe ser coseno (es {params.distance})."
    # Si ya existe, debe empezar de cero
    cliente.upsert(COLECCION, points=[PointStruct(id=99, vector=[1, 0, 0, 0], payload={})])
    m.crear_coleccion(cliente, COLECCION)
    assert cliente.count(COLECCION).count == 0, (
        "Al llamar de nuevo a crear_coleccion, la colección debe quedar vacía (bórrala antes de crearla)."
    )


def test_inserta_todos_los_productos_con_su_payload(m):
    cliente = _cliente()
    m.crear_coleccion(cliente, COLECCION)
    n = m.insertar_productos(cliente, COLECCION, [dict(p) for p in PRODUCTOS])
    assert n == 8, f"insertar_productos debe devolver cuántos insertó (8), devolvió {n}."
    assert cliente.count(COLECCION).count == 8, "En la colección deberían quedar 8 puntos."
    punto = cliente.retrieve(COLECCION, ids=[4])[0]
    assert punto.payload == {"nombre": "Café Aurora", "categoria": "autor", "precio": 3900}, (
        "El payload debe tener todas las claves del producto MENOS 'id' y 'vector'. "
        f"El del id 4 quedó así: {punto.payload}"
    )


def test_busca_sin_filtro_el_mas_parecido(m):
    cliente = _preparar(m)
    r = m.buscar_productos(cliente, COLECCION, [1.0, 0.0, 0.0, 0.0], k=3)  # "lo más intenso"
    assert isinstance(r, list) and len(r) == 3, f"Con k=3 debes devolver una lista de 3 resultados, no {r!r}."
    assert {"id", "score", "nombre"} <= set(r[0]), (
        f"Cada resultado debe ser el payload + 'id' + 'score'. El primero tiene: {sorted(r[0])}"
    )
    assert [x["nombre"] for x in r] == ["Espresso", "Agujero Negro", "Eclipse"], (
        f"Para [1, 0, 0, 0] esperaba Espresso, Agujero Negro, Eclipse. Obtuve {[x['nombre'] for x in r]}."
    )
    assert r[0]["score"] >= r[1]["score"] >= r[2]["score"], "Los resultados deben ir de mayor a menor score."


def test_filtra_por_categoria(m):
    cliente = _preparar(m)
    r = m.buscar_productos(cliente, COLECCION, [1.0, 0.0, 0.0, 0.0], k=2, categoria="autor")
    assert [x["nombre"] for x in r] == ["Agujero Negro", "Eclipse"], (
        "Filtrando por categoría 'autor', lo más intenso es Agujero Negro y luego Eclipse. "
        f"Obtuve {[x['nombre'] for x in r]}. Si te faltan resultados, quizá filtraste DESPUÉS de buscar "
        "(el filtro va en query_filter)."
    )
    assert all(x["categoria"] == "autor" for x in r), "Todos los resultados deben ser de la categoría pedida."


def test_filtra_por_precio_maximo_dentro_de_la_busqueda(m):
    cliente = _preparar(m)
    r = m.buscar_productos(cliente, COLECCION, [0.0, 1.0, 0.0, 0.0], k=3, precio_max=2000)
    assert [x["nombre"] for x in r] == ["Espresso"], (
        "Solo el Espresso ($1.800) cuesta 2000 o menos, así que debe ser el único resultado aunque no tenga leche. "
        f"Obtuve {[x['nombre'] for x in r]}. Si te salió una lista vacía, quizá filtraste DESPUÉS de buscar el top-k."
    )
    r = m.buscar_productos(cliente, COLECCION, [0.0, 1.0, 0.0, 0.0], k=3, categoria="clasico", precio_max=2900)
    assert [x["nombre"] for x in r] == ["Capuccino", "Espresso"], (
        "Con categoría 'clasico' y precio <= 2900 quedan Capuccino (cuesta exactamente $2.900, así que SÍ entra) "
        "y Espresso ($1.800); el Latte ($3.000) no entra. "
        f"Obtuve {[x['nombre'] for x in r]}. ¿Usas 'menor o igual' (lte) y no 'menor que' (lt)? "
        "¿Combinas las dos condiciones en el mismo Filter(must=[...])?"
    )
