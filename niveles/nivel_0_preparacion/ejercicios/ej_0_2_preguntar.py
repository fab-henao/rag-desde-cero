"""Ejercicio 0.2 · Tu primera función que habla con la IA local

Necesitas Ollama encendido y el modelo del curso descargado (`ollama list` debe mostrarlo).

Completa dos funciones:

1) preguntar_al_modelo(pregunta) -> str
   Envía la pregunta al LLM con la librería `ollama` y devuelve SOLO el texto de la respuesta,
   sin espacios ni saltos de línea al principio o al final.
   - Usa el cliente `cliente` y la constante MODELO_LLM que ya están preparados abajo
     (nunca escribas el nombre del modelo "a fuego").
   - Usa temperatura 0 (options={"temperature": 0}) para que las respuestas varíen lo menos posible.
   - La respuesta de cliente.chat(...) trae el texto en  respuesta.message.content
       preguntar_al_modelo("¿Cuánto es 2 + 3? Responde solo con el número.")  ->  "5"

2) medir_respuesta(pregunta) -> dict
   Igual que la anterior, pero devuelve también las métricas de velocidad que vimos en la lección 02:
       {
           "texto": "...",                # el texto de la respuesta, sin espacios en los extremos
           "tokens": 19,                  # respuesta.eval_count
           "segundos": 0.22,              # respuesta.eval_duration pasado de nanosegundos a segundos
           "tokens_por_segundo": 86.4,    # tokens / segundos (0.0 si segundos es 0)
       }
   Recuerda: 1 segundo = 1_000_000_000 nanosegundos. Usa eval_duration (solo el tiempo generando),
   no total_duration: este último incluye la carga del modelo y haría parecer al modelo más lento.
   Una de las pruebas reemplaza `cliente` por uno "falso" con números conocidos para revisar tus
   cuentas, así que usa la variable `cliente` de este archivo para llamar al modelo.

Corrige con:      uv run curso ejercicio 0.2
¿Atascado/a?      uv run curso pista 0.2
Prueba a mano:    uv run python niveles/nivel_0_preparacion/ejercicios/ej_0_2_preguntar.py
"""
import ollama

from comun.config import MODELO_LLM, OLLAMA_URL

# Ya preparado para ti: el cliente que habla con Ollama en http://localhost:11434
cliente = ollama.Client(host=OLLAMA_URL)
NS_POR_SEGUNDO = 1_000_000_000


def preguntar_al_modelo(pregunta: str) -> str:
    """Envía `pregunta` al modelo MODELO_LLM (temperatura 0) y devuelve el texto de la respuesta, limpio."""
    raise NotImplementedError("TODO: llama a cliente.chat(model=..., messages=[...], options=...) y devuelve el texto")


def medir_respuesta(pregunta: str) -> dict:
    """Como preguntar_al_modelo, pero devuelve {"texto", "tokens", "segundos", "tokens_por_segundo"}."""
    raise NotImplementedError("TODO: usa eval_count y eval_duration de la respuesta de cliente.chat(...)")


if __name__ == "__main__":
    print("Modelo en uso:", MODELO_LLM)
    print(preguntar_al_modelo("Saluda en una frase corta."))
    print(medir_respuesta("Nombra tres tipos de café en una sola línea."))
