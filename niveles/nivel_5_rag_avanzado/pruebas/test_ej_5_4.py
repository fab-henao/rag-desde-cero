"""Pruebas del ejercicio 5.4 (evaluar un buscador). Usan un buscador FALSO: no necesitan servicios."""
REQUIERE = []

DATASET = [
    {"id": "e01", "pregunta": "¿Cuánto cuesta el Café Aurora?", "fuente": "menu.md", "debe_contener": "$3.900"},
    {"id": "e04", "pregunta": "La máquina muestra el código E-47, ¿qué significa?", "fuente": "maquina_vesta_3000.md", "debe_contener": "caudalímetro"},
    {"id": "e05", "pregunta": "¿Cuántos días libres al año me corresponden por vacaciones?", "fuente": "politicas_empleados.md", "debe_contener": "15 días hábiles"},
    {"id": "e17", "pregunta": "¿Qué código de cliente doy al llamar al soporte técnico?", "fuente": "maquina_vesta_3000.md", "debe_contener": "NB-2207"},
    {"id": "e20", "pregunta": "¿Cuál es la capital de Francia?", "fuente": None, "debe_contener": None, "fuera_de_dominio": True},
]


def T(fuente, texto):
    return {"fuente": fuente, "seccion": "", "texto": texto, "score": 0.5}


AURORA = T("menu.md", "Café Aurora: espresso, leche de avena, cardamomo y miel de ulmo. Precio: $3.900.")
CLASICOS = T("menu.md", "Espresso $1.800 · Americano $2.200 · Latte $3.000")
E47 = T("maquina_vesta_3000.md", "E-47: Fallo del caudalímetro del grupo 2. Puedes seguir trabajando solo con el grupo 1.")
E12 = T("maquina_vesta_3000.md", "E-12: Temperatura de caldera baja. Espera 10 minutos sin usar la máquina.")
SERVICIO = T("maquina_vesta_3000.md", "El servicio técnico es Técnica Andes. Indica el código de cliente NB-2207.")
TURNOS = T("politicas_empleados.md", "Hay dos turnos: mañana (7:00 a 15:00) y tarde (14:00 a 22:00).")
FAQ_FALSO = T("preguntas_frecuentes.md", "Texto que menciona $3.900 pero en otra fuente.")

RESPUESTAS = {
    "¿Cuánto cuesta el Café Aurora?": [AURORA, CLASICOS, TURNOS, E12],              # posición 1, 1 relevante
    "La máquina muestra el código E-47, ¿qué significa?": [E12, SERVICIO, E47, TURNOS],  # posición 3
    "¿Cuántos días libres al año me corresponden por vacaciones?": [TURNOS, CLASICOS, E12, AURORA],  # no está
    "¿Qué código de cliente doy al llamar al soporte técnico?": [E47, SERVICIO, SERVICIO, AURORA],  # posición 2, 2 relevantes
}


class BuscadorFalso:
    """Imita a `buscar`: devuelve trozos fijos y anota cómo lo llamaron."""

    def __init__(self, respuestas, extra=0):
        self.respuestas, self.extra, self.llamadas = respuestas, extra, []

    def __call__(self, pregunta, k):
        self.llamadas.append((pregunta, k))
        if pregunta not in self.respuestas:
            raise AssertionError(f"Se buscó una pregunta que no debía buscarse: {pregunta!r}")
        return list(self.respuestas[pregunta])[: k + self.extra]


def _cerca(a, b, tol=1e-6):
    return abs(a - b) <= tol


def test_devuelve_las_claves_pedidas(m):
    r = m.evaluar_buscador(BuscadorFalso(RESPUESTAS), DATASET, k=4)
    assert isinstance(r, dict), "evaluar_buscador debe devolver un dict."
    faltan = {"hit_rate", "mrr", "precision", "n_preguntas", "fallos"} - set(r)
    assert not faltan, f"Faltan claves en el resultado: {sorted(faltan)}"


def test_salta_fuera_de_dominio_y_pasa_k(m):
    buscador = BuscadorFalso(RESPUESTAS)
    r = m.evaluar_buscador(buscador, DATASET, k=4)
    assert r["n_preguntas"] == 4, (
        f"Hay 4 preguntas dentro de dominio y contaste {r['n_preguntas']}. Salta las que tienen fuera_de_dominio.")
    assert all(k == 4 for _, k in buscador.llamadas), "Debes llamar a funcion_busqueda(pregunta, k) con el k recibido."
    assert len(buscador.llamadas) == 4, "La pregunta fuera de dominio no se debe buscar."


def test_metricas_correctas(m):
    r = m.evaluar_buscador(BuscadorFalso(RESPUESTAS), DATASET, k=4)
    assert _cerca(r["hit_rate"], 3 / 4), f"hit_rate debería ser 3/4 = 0.75 y obtuve {r['hit_rate']}."
    esperado_mrr = (1 + 1 / 3 + 0 + 1 / 2) / 4
    assert _cerca(r["mrr"], esperado_mrr), (
        f"mrr debería ser (1 + 1/3 + 0 + 1/2)/4 ≈ {esperado_mrr:.4f} y obtuve {r['mrr']}. ¿Posiciones desde 1?")
    esperado_prec = (1 / 4 + 1 / 4 + 0 / 4 + 2 / 4) / 4
    assert _cerca(r["precision"], esperado_prec), (
        f"precision debería ser (1/4 + 1/4 + 0 + 2/4)/4 = {esperado_prec} y obtuve {r['precision']}. "
        "En e17 hay DOS trozos relevantes entre los 4.")
    assert r["fallos"] == ["e05"], f"La única pregunta sin relevantes es e05 y obtuve fallos={r['fallos']}."


def test_usa_solo_los_k_primeros(m):
    # El buscador devuelve 2 trozos de más: el relevante de e04 queda en la posición 3, fuera de k=2
    r = m.evaluar_buscador(BuscadorFalso(RESPUESTAS, extra=2), DATASET, k=2)
    assert _cerca(r["hit_rate"], 2 / 4), (
        "Con k=2 solo aciertan e01 (pos. 1) y e17 (pos. 2). Si la función devuelve de más, recorta con resultados[:k].")
    assert r["fallos"] == ["e04", "e05"], f"Con k=2 fallan e04 y e05, y obtuve {r['fallos']}."


def test_relevante_exige_la_fuente_correcta(m):
    respuestas = dict(RESPUESTAS)
    respuestas["¿Cuánto cuesta el Café Aurora?"] = [FAQ_FALSO, CLASICOS, TURNOS, E12]
    r = m.evaluar_buscador(BuscadorFalso(respuestas), DATASET, k=4)
    assert "e01" in r["fallos"], (
        "Un trozo con '$3.900' pero de otra fuente NO es relevante. Usa la función es_relevante(trozo, item).")


def test_dataset_sin_preguntas_validas(m):
    r = m.evaluar_buscador(BuscadorFalso({}), [DATASET[-1]], k=4)
    assert r["n_preguntas"] == 0 and r["hit_rate"] == 0.0 and r["mrr"] == 0.0 and r["fallos"] == [], (
        "Si solo hay preguntas fuera de dominio: n_preguntas 0, métricas 0.0 y fallos [] (sin dividir por cero).")
