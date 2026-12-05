"""Ejercicio 0.1 · Funciones de diagnóstico del laboratorio

Vas a escribir las piezas de un "verificador de entorno" como el de la lección 01, pero
como funciones puras: reciben datos y devuelven datos. No necesitan Ollama, Docker ni internet,
así que puedes probarlas en cualquier momento.

Completa las 4 funciones que tienen `raise NotImplementedError(...)`.

1) nombre_completo(modelo) -> str
   Ollama asume la etiqueta ":latest" cuando no escribes ninguna. Además, la gente escribe los
   nombres con mayúsculas o espacios de más. Esta función deja el nombre en su forma "oficial":
       nombre_completo("bge-m3")        -> "bge-m3:latest"
       nombre_completo(" BGE-M3 ")      -> "bge-m3:latest"
       nombre_completo("gemma3:4b")     -> "gemma3:4b"
       nombre_completo("llama3.1:8b")   -> "llama3.1:8b"

2) modelos_faltantes(instalados, requeridos) -> list[str]
   Devuelve los modelos de `requeridos` que NO están en `instalados`, comparando con
   nombre_completo (así "bge-m3" y "bge-m3:latest" cuentan como el mismo).
   - Respeta el orden de `requeridos`.
   - No repitas un modelo aunque aparezca dos veces en `requeridos`.
   - Devuelve cada modelo con el nombre tal como venía en `requeridos`.
       modelos_faltantes(["bge-m3:latest", "llama3.1:8b"], ["bge-m3", "gemma3:4b"]) -> ["gemma3:4b"]
       modelos_faltantes([], ["gemma3:4b", "bge-m3", "gemma3:4b"])               -> ["gemma3:4b", "bge-m3"]

3) formatear_informe(resultados) -> str
   Recibe un diccionario {nombre_de_la_comprobación: True/False} y devuelve un texto así
   (una línea por comprobación en el mismo orden, una línea vacía y el total):
       formatear_informe({"Ollama responde": True, "Qdrant responde": False})
       ->
       "✅ Ollama responde\n❌ Qdrant responde\n\n1 de 2 comprobaciones OK"
   Usa las constantes ICONO_OK e ICONO_FALLO que ya están definidas.

4) diagnosticar(mensaje_error) -> str
   Recibe el texto de un error real y devuelve UNA categoría. Sin distinguir mayúsculas, revisa
   las reglas EN ESTE ORDEN y devuelve la primera que se cumpla:
     a) "puerto_ocupado"  si contiene "port is already allocated", "address already in use",
                           "only one usage of each socket address" o "solo se permite un uso"
     b) "docker_apagado"  si contiene "docker" y además "pipe" o "daemon"
     c) "modelo_faltante" si contiene "model" y además "not found"
     d) "ollama_apagado"  si contiene "ollama" o "11434"
     e) "qdrant_apagado"  si contiene "qdrant" o "6333"
     f) "desconocido"     en cualquier otro caso
   ¿Por qué importa el orden? "Bind for 0.0.0.0:6333 failed: port is already allocated" contiene
   "6333", pero el problema NO es que Qdrant esté apagado: es que otro programa ocupa el puerto.

Corrige con:      uv run curso ejercicio 0.1
¿Atascado/a?      uv run curso pista 0.1
Prueba a mano:    uv run python niveles/nivel_0_preparacion/ejercicios/ej_0_1_diagnostico.py
"""

ICONO_OK = "✅"
ICONO_FALLO = "❌"


def nombre_completo(modelo: str) -> str:
    """Devuelve el nombre del modelo sin espacios, en minúsculas y con etiqueta (":latest" si no traía)."""
    raise NotImplementedError("TODO: limpia el nombre y añade ':latest' si no tiene ':'")


def modelos_faltantes(instalados: list[str], requeridos: list[str]) -> list[str]:
    """Modelos de `requeridos` que no están en `instalados` (en orden, sin repetir, con su nombre original)."""
    raise NotImplementedError("TODO: compara usando nombre_completo() en ambos lados")


def formatear_informe(resultados: dict[str, bool]) -> str:
    """Convierte {comprobación: ok} en un informe de texto con iconos y un total al final."""
    raise NotImplementedError("TODO: una línea por comprobación, una línea vacía y 'X de N comprobaciones OK'")


def diagnosticar(mensaje_error: str) -> str:
    """Clasifica un mensaje de error en: puerto_ocupado, docker_apagado, modelo_faltante,
    ollama_apagado, qdrant_apagado o desconocido (revisando las reglas en orden)."""
    raise NotImplementedError("TODO: pasa el mensaje a minúsculas y revisa las reglas a) ... f) en orden")


if __name__ == "__main__":
    # Prueba rápida a mano (cuando completes las funciones):
    print(nombre_completo(" BGE-M3 "))
    print(modelos_faltantes(["bge-m3:latest", "llama3.1:8b"], ["bge-m3", "gemma3:4b"]))
    print(formatear_informe({"Ollama responde": True, "Qdrant responde": False}))
    print(diagnosticar("model 'gemma3:4b' not found (status code: 404)"))
