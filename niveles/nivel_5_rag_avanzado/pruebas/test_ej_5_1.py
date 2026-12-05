"""Pruebas del ejercicio 5.1 (métricas de recuperación). No necesitan servicios."""
REQUIERE = []

# Rankings inspirados en Nébula Café: ids "fuente::sección::n"
AURORA = "menu.md::Bebidas de autor::0"
ALERGENOS = "menu.md::Alérgenos::0"
CLASICOS = "menu.md::Cafés clásicos::0"
E47 = "maquina_vesta_3000.md::Códigos de error::1"
E12 = "maquina_vesta_3000.md::Códigos de error::0"
SERVICIO = "maquina_vesta_3000.md::Servicio técnico::0"
VACACIONES = "politicas_empleados.md::Vacaciones::0"
TURNOS = "politicas_empleados.md::Turnos::0"

RANKINGS = [
    [AURORA, CLASICOS, ALERGENOS, TURNOS],    # "¿Cuánto cuesta el Café Aurora?"  -> relevante en posición 1
    [E12, SERVICIO, E47, VACACIONES],         # "¿Qué significa E-47?"            -> relevante en posición 3
    [TURNOS, ALERGENOS, CLASICOS, AURORA],    # "¿Cuántos días de vacaciones?"   -> no aparece
    [ALERGENOS, SERVICIO, E12, AURORA],       # "¿Qué código doy al soporte?"    -> relevante en posición 2
]
RELEVANTES = [{AURORA}, {E47}, {VACACIONES}, {SERVICIO}]


def _cerca(a, b, tol=1e-6):
    return abs(a - b) <= tol


def test_hit_rate_con_distintos_k(m):
    assert _cerca(m.hit_rate_at_k(RANKINGS, RELEVANTES, 1), 0.25), (
        "Con k=1 solo la primera pregunta tiene el relevante arriba: el hit rate debería ser 1/4. "
        "¿Estás mirando solo los k primeros (ranking[:k])?")
    assert _cerca(m.hit_rate_at_k(RANKINGS, RELEVANTES, 2), 0.5), "Con k=2 aciertan 2 de 4 preguntas."
    assert _cerca(m.hit_rate_at_k(RANKINGS, RELEVANTES, 4), 0.75), (
        "Con k=4 aciertan 3 de 4 (la de vacaciones nunca aparece). Recuerda: hit = al menos UNO relevante.")


def test_mrr_premia_la_posicion(m):
    esperado = (1 / 1 + 1 / 3 + 0 + 1 / 2) / 4
    valor = m.mrr(RANKINGS, RELEVANTES)
    assert _cerca(valor, esperado), (
        f"El MRR debería ser (1 + 1/3 + 0 + 1/2) / 4 ≈ {esperado:.4f} y obtuve {valor}. "
        "¿Empiezas a contar posiciones en 1? ¿Usas solo el PRIMER relevante?")


def test_recall_con_varios_relevantes(m):
    rankings = [["a", "b", "c", "d"], ["x", "y", "z", "w"]]
    relevantes = [{"a", "c"}, {"y"}]
    assert _cerca(m.recall_at_k(rankings, relevantes, 2), (0.5 + 1.0) / 2), (
        "Pregunta 1: en los 2 primeros está 'a' pero no 'c' -> 1/2. Pregunta 2: 'y' está -> 1. Promedio 0.75.")
    assert _cerca(m.recall_at_k(rankings, relevantes, 4), 1.0), "Con k=4 se encuentran todos los relevantes."
    # Un id repetido en el ranking no debe contarse dos veces
    assert _cerca(m.recall_at_k([["a", "a", "b"]], [{"a", "c"}], 3), 0.5), (
        "Si el mismo id aparece dos veces, cuenta una sola vez: usa relevantes DISTINTOS (un set).")


def test_ignora_preguntas_fuera_de_dominio(m):
    rankings = RANKINGS + [[AURORA, E12, TURNOS, SERVICIO]]  # "¿Cuál es la capital de Francia?"
    relevantes = RELEVANTES + [set()]
    assert _cerca(m.hit_rate_at_k(rankings, relevantes, 4), 0.75), (
        "La pregunta con relevantes vacíos (fuera de dominio) no debe contar en el promedio del hit rate.")
    assert _cerca(m.mrr(rankings, relevantes), (1 + 1 / 3 + 0 + 1 / 2) / 4), (
        "La pregunta fuera de dominio tampoco debe contar en el MRR.")
    assert _cerca(m.recall_at_k(rankings, relevantes, 4), 0.75), (
        "Ni en el recall (además, dividir por len(set()) daría ZeroDivisionError).")


def test_casos_vacios_devuelven_cero(m):
    assert m.hit_rate_at_k([], [], 3) == 0.0, "Sin preguntas, el hit rate debe ser 0.0 (no un error)."
    assert m.mrr([["a"]], [set()]) == 0.0, "Si todas las preguntas son fuera de dominio, devuelve 0.0."
    assert m.recall_at_k([], [], 3) == 0.0, "Sin preguntas, el recall debe ser 0.0."
