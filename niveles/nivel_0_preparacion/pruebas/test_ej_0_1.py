"""Pruebas del ejercicio 0.1 (no necesitan servicios)."""

REQUIERE = []


def test_nombre_completo_agrega_latest_y_limpia(m):
    assert m.nombre_completo("bge-m3") == "bge-m3:latest", \
        "Un modelo sin etiqueta debe terminar en ':latest' ('bge-m3' -> 'bge-m3:latest')."
    assert m.nombre_completo("gemma3:4b") == "gemma3:4b", \
        "Si el nombre ya trae etiqueta (tiene ':'), no le agregues nada."
    assert m.nombre_completo("  BGE-M3 ") == "bge-m3:latest", \
        "Quita los espacios de los extremos y pasa todo a minúsculas antes de mirar la etiqueta."
    assert m.nombre_completo("llama3.1:8b") == "llama3.1:8b", \
        "Un punto en el nombre ('llama3.1') no es una etiqueta: solo cuenta lo que va después de ':'."


def test_modelos_faltantes_entiende_latest(m):
    instalados = ["gemma3:4b", "bge-m3:latest", "nomic-embed-text:latest", "llama3.1:8b"]
    assert m.modelos_faltantes(instalados, ["bge-m3", "gemma3:4b"]) == [], \
        "'bge-m3' y 'bge-m3:latest' son el mismo modelo: si está instalado, no falta nada."
    assert m.modelos_faltantes(["bge-m3:latest", "llama3.1:8b"], ["bge-m3", "gemma3:4b"]) == ["gemma3:4b"], \
        "Con bge-m3:latest y llama3.1:8b instalados, solo debería faltar gemma3:4b."
    assert m.modelos_faltantes(["gemma3:1b"], ["gemma3:4b"]) == ["gemma3:4b"], \
        "gemma3:1b y gemma3:4b son modelos DISTINTOS (otra etiqueta = otro tamaño)."


def test_modelos_faltantes_orden_sin_repetir_y_nombre_original(m):
    resultado = m.modelos_faltantes([], ["gemma3:4b", "BGE-M3", "gemma3:4b", "bge-m3:latest"])
    assert isinstance(resultado, list), "Debe devolver una lista."
    assert resultado == ["gemma3:4b", "BGE-M3"], (
        f"Obtuve {resultado}. Esperaba los faltantes en el orden de 'requeridos', sin repetir "
        "(compara con nombre_completo) y escritos tal como venían en 'requeridos'."
    )


def test_formatear_informe(m):
    texto = m.formatear_informe({"Ollama responde": True, "Qdrant responde": False})
    esperado = "✅ Ollama responde\n❌ Qdrant responde\n\n1 de 2 comprobaciones OK"
    assert texto == esperado, f"El informe no tiene el formato pedido.\nObtuve:\n{texto!r}\nEsperaba:\n{esperado!r}"
    texto3 = m.formatear_informe({"Python 3.12": True, "Modelo bge-m3": True, "Modelo gemma3:4b": True})
    assert texto3.endswith("3 de 3 comprobaciones OK"), "El total debe contar cuántas comprobaciones son True."
    assert texto3.splitlines()[0] == "✅ Python 3.12", "Respeta el orden del diccionario y usa ICONO_OK."


def test_diagnosticar_errores_reales(m):
    casos = {
        "Error response from daemon: Bind for 0.0.0.0:6333 failed: port is already allocated": "puerto_ocupado",
        "Error: listen tcp 127.0.0.1:11434: bind: Only one usage of each socket address "
        "(protocol/network address/port) is normally permitted.": "puerto_ocupado",
        "error during connect: open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.":
            "docker_apagado",
        "ollama._types.ResponseError: model 'gemma3:4b' not found (status code: 404)": "modelo_faltante",
        "ConnectionError: Failed to connect to Ollama. Please check that Ollama is downloaded, running and accessible.":
            "ollama_apagado",
        "URLError: <urlopen error [WinError 10061]> al llamar a http://localhost:6333/collections": "qdrant_apagado",
        "NameError: name 'respuesta' is not defined": "desconocido",
    }
    for mensaje, esperado in casos.items():
        obtenido = m.diagnosticar(mensaje)
        assert obtenido == esperado, (
            f"Para el error:\n  {mensaje}\nesperaba '{esperado}' y obtuve '{obtenido}'. "
            "Revisa que compares en minúsculas y que sigas las reglas en el orden a) ... f)."
        )
