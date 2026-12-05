"""Pruebas del ejercicio 0.2 (necesitan Ollama encendido y el modelo del curso descargado)."""
import math

import ollama

REQUIERE = ["ollama"]


class _ClienteFalso:
    """Imita a ollama.Client con una respuesta fija, para comprobar las cuentas sin depender del modelo."""

    def __init__(self):
        self.llamadas = []

    def chat(self, *args, **kwargs):
        self.llamadas.append((args, kwargs))
        return ollama.ChatResponse(
            model="falso",
            message=ollama.Message(role="assistant", content="  Espresso, latte y cortado.\n"),
            done=True,
            eval_count=50,
            eval_duration=2_000_000_000,   # 2 s generando
            load_duration=6_000_000_000,   # 6 s cargando el modelo (NO cuenta para la velocidad)
            total_duration=8_500_000_000,
        )


def test_medir_respuesta_con_numeros_conocidos(m):
    """Con una respuesta fija: 50 tokens en 2 s de generación -> 25 tokens/s."""
    original = getattr(m, "cliente", None)
    falso = _ClienteFalso()
    m.cliente = falso
    try:
        datos = m.medir_respuesta("Nombra tres bebidas.")
    finally:
        m.cliente = original
    if not falso.llamadas:
        return  # no usaste la variable `cliente` (p. ej. llamaste a ollama.chat): las otras pruebas te cubren
    assert datos["texto"] == "Espresso, latte y cortado.", \
        f"'texto' debe ser message.content sin espacios en los extremos; obtuve {datos['texto']!r}."
    assert datos["tokens"] == 50, f"'tokens' debe ser eval_count (50 en esta prueba); obtuve {datos['tokens']!r}."
    assert math.isclose(datos["segundos"], 2.0, rel_tol=1e-6), (
        f"'segundos' debería ser 2.0 y obtuve {datos['segundos']!r}. Usa eval_duration (tiempo generando), "
        "no total_duration ni load_duration, y pásalo de nanosegundos a segundos."
    )
    assert math.isclose(datos["tokens_por_segundo"], 25.0, rel_tol=1e-6), \
        f"50 tokens en 2 s son 25 tokens/s; obtuve {datos['tokens_por_segundo']!r}."


def test_preguntar_devuelve_texto_limpio(m):
    respuesta = m.preguntar_al_modelo("¿Cuánto es 2 + 3? Responde solo con el número, sin nada más.")
    assert isinstance(respuesta, str), \
        f"Debe devolver un str (el texto), no {type(respuesta).__name__}. Busca el texto en respuesta.message.content."
    assert respuesta, "La respuesta está vacía. ¿Estás devolviendo el contenido del mensaje?"
    assert respuesta == respuesta.strip(), "Quita los espacios y saltos de línea de los extremos (pista: .strip())."
    assert "5" in respuesta, f"Le preguntamos 2 + 3 y respondió {respuesta!r}. ¿Estás enviando la pregunta como mensaje 'user'?"


def test_preguntar_lee_un_dato_de_nebula_cafe(m):
    pregunta = (
        "Lee este fragmento de la carta de Nébula Café: 'Café Aurora: espresso, leche de avena, cardamomo "
        "y miel de ulmo. Precio: $3.900.' ¿Cuánto cuesta el Café Aurora? Responde solo con el precio."
    )
    respuesta = m.preguntar_al_modelo(pregunta)
    assert isinstance(respuesta, str), "preguntar_al_modelo debe devolver el texto (str) de la respuesta."
    limpio = respuesta.replace(".", "").replace(",", "").replace(" ", "")
    assert "3900" in limpio, (
        f"El precio correcto es $3.900 y la respuesta fue {respuesta!r}. "
        "Comprueba que envías la pregunta completa al modelo."
    )


def test_medir_respuesta_trae_las_claves(m):
    datos = m.medir_respuesta("Di solo la palabra: hola")
    assert isinstance(datos, dict), "medir_respuesta debe devolver un diccionario."
    faltan = {"texto", "tokens", "segundos", "tokens_por_segundo"} - set(datos)
    assert not faltan, f"Al diccionario le faltan las claves: {sorted(faltan)}"
    assert isinstance(datos["texto"], str) and datos["texto"] == datos["texto"].strip() and datos["texto"], \
        "'texto' debe ser el texto de la respuesta, no vacío y sin espacios en los extremos."


def test_medir_respuesta_calcula_bien_la_velocidad(m):
    datos = m.medir_respuesta("Nombra tres bebidas de una cafetería, separadas por comas.")
    assert isinstance(datos["tokens"], int) and datos["tokens"] > 0, \
        "'tokens' debe ser un entero positivo: es eval_count de la respuesta."
    assert 0 < datos["segundos"] < 120, (
        f"'segundos' vale {datos['segundos']}. eval_duration viene en NANOsegundos: "
        "divídelo entre 1_000_000_000 para pasarlo a segundos."
    )
    esperado = datos["tokens"] / datos["segundos"]
    assert math.isclose(datos["tokens_por_segundo"], esperado, rel_tol=0.01), \
        "'tokens_por_segundo' debe ser tokens ÷ segundos (con los mismos valores que devuelves)."
