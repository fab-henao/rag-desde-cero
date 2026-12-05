"""Pruebas del ejercicio 2.4 (usan embeddings reales de bge-m3 a través de Ollama).

Los casos son inequívocos: la candidata correcta gana por un margen amplio (más de 0.2).
"""
REQUIERE = ["ollama"]

CLIENTES = [
    "Se admiten perros y gatos con correa o transportín en la terraza y en el salón principal.",
    "El wifi es gratuito. La red se llama Nebula-Clientes.",
    "Cada persona tiene 15 días hábiles de vacaciones al año.",
]
MENU_Y_MAQUINA = [
    "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $3.900.",
    "Al cierre de cada día se hace un retrolavado de ambos grupos.",
    "Las propinas se reparten cada semana en partes iguales.",
]


def test_encuentra_la_respuesta_en_espanol(m):
    texto, _ = m.frase_mas_parecida("¿Hay internet gratis?", CLIENTES)
    assert texto == CLIENTES[1], "Para '¿Hay internet gratis?' la más parecida debería ser la frase del wifi. ¿Ordenas de MAYOR a menor similitud?"
    texto, _ = m.frase_mas_parecida("¿Cuántos días libres tengo al año?", CLIENTES)
    assert texto == CLIENTES[2], "Para '¿Cuántos días libres tengo al año?' la más parecida debería ser la frase de vacaciones"


def test_funciona_entre_idiomas(m):
    texto, _ = m.frase_mas_parecida("Can I bring my dog?", CLIENTES)
    assert texto == CLIENTES[0], "Una pregunta en inglés sobre perros debería encontrar la frase de mascotas (bge-m3 es multilingüe)"
    texto, _ = m.frase_mas_parecida("How much does the Café Aurora cost?", MENU_Y_MAQUINA)
    assert texto == MENU_Y_MAQUINA[0], "La pregunta en inglés por el precio del Café Aurora debería encontrar la línea del menú"


def test_ranking_completo_y_ordenado(m):
    r = m.ranking("¿Cómo se limpia la máquina al final del día?", MENU_Y_MAQUINA)
    assert isinstance(r, list) and len(r) == len(MENU_Y_MAQUINA), "ranking debe devolver una lista con una tupla por cada candidata"
    assert sorted(t for t, _ in r) == sorted(MENU_Y_MAQUINA), "ranking debe incluir cada candidata exactamente una vez (y el texto sin modificar)"
    sims = [s for _, s in r]
    assert all(isinstance(s, float) for s in sims), "Cada similitud debe ser un float de Python (usa float(...))"
    assert all(-1.0001 <= s <= 1.0001 for s in sims), "Una similitud coseno siempre está entre -1 y 1"
    assert sims == sorted(sims, reverse=True), "El ranking debe ir de MÁS a MENOS parecida"
    assert r[0][0] == MENU_Y_MAQUINA[1], "Para la limpieza de la máquina, la primera debería ser la frase del retrolavado"


def test_la_misma_frase_tiene_similitud_uno(m):
    candidatas = ["Las propinas se reparten cada semana en partes iguales.", "El wifi es gratuito."]
    texto, sim = m.frase_mas_parecida("El wifi es gratuito.", candidatas)
    assert texto == "El wifi es gratuito.", "Si la consulta aparece tal cual entre las candidatas, debería ganar"
    assert abs(sim - 1.0) < 1e-3, f"Un texto comparado consigo mismo debe tener similitud 1 (obtuve {sim:.4f}). ¿Usas la similitud coseno?"


def test_lista_vacia_lanza_value_error(m):
    try:
        m.ranking("¿Puedo ir con mi mascota?", [])
    except ValueError:
        pass
    else:
        raise AssertionError("Si no hay candidatas, ranking debe lanzar ValueError")
