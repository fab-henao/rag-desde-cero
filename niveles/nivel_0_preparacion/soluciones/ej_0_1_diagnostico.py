"""Ejercicio 0.1 · Funciones de diagnóstico del laboratorio (SOLUCIÓN DE REFERENCIA)."""

ICONO_OK = "✅"
ICONO_FALLO = "❌"


def nombre_completo(modelo: str) -> str:
    """Normaliza el nombre de un modelo de Ollama."""
    modelo = modelo.strip().lower()
    return modelo if ":" in modelo else f"{modelo}:latest"


def modelos_faltantes(instalados: list[str], requeridos: list[str]) -> list[str]:
    """Modelos requeridos que no están instalados (en orden, sin repetir, con su nombre original)."""
    disponibles = {nombre_completo(m) for m in instalados}
    faltan: list[str] = []
    vistos: set[str] = set()
    for modelo in requeridos:
        clave = nombre_completo(modelo)
        if clave not in disponibles and clave not in vistos:
            faltan.append(modelo)
        vistos.add(clave)
    return faltan


def formatear_informe(resultados: dict[str, bool]) -> str:
    """Convierte {comprobación: ok} en un informe de texto."""
    lineas = [f"{ICONO_OK if ok else ICONO_FALLO} {nombre}" for nombre, ok in resultados.items()]
    correctas = sum(1 for ok in resultados.values() if ok)
    lineas.append("")
    lineas.append(f"{correctas} de {len(resultados)} comprobaciones OK")
    return "\n".join(lineas)


def diagnosticar(mensaje_error: str) -> str:
    """Clasifica un mensaje de error en una categoría de problema."""
    m = mensaje_error.lower()
    senales_puerto = (
        "port is already allocated",
        "address already in use",
        "only one usage of each socket address",
        "solo se permite un uso",
    )
    if any(senal in m for senal in senales_puerto):
        return "puerto_ocupado"
    if "docker" in m and ("pipe" in m or "daemon" in m):
        return "docker_apagado"
    if "model" in m and "not found" in m:
        return "modelo_faltante"
    if "ollama" in m or "11434" in m:
        return "ollama_apagado"
    if "qdrant" in m or "6333" in m:
        return "qdrant_apagado"
    return "desconocido"


if __name__ == "__main__":
    print(nombre_completo(" BGE-M3 "))
    print(modelos_faltantes(["bge-m3:latest", "llama3.1:8b"], ["bge-m3", "gemma3:4b"]))
    print(formatear_informe({"Ollama responde": True, "Qdrant responde": False}))
    print(diagnosticar("model 'gemma3:4b' not found (status code: 404)"))
