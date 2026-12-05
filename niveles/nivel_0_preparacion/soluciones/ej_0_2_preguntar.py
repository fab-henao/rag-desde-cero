"""Ejercicio 0.2 · Tu primera función que habla con la IA local (SOLUCIÓN DE REFERENCIA)."""
import ollama

from comun.config import MODELO_LLM, OLLAMA_URL

cliente = ollama.Client(host=OLLAMA_URL)
NS_POR_SEGUNDO = 1_000_000_000


def _llamar(pregunta: str):
    return cliente.chat(
        model=MODELO_LLM,
        messages=[{"role": "user", "content": pregunta}],
        options={"temperature": 0},
    )


def preguntar_al_modelo(pregunta: str) -> str:
    """Envía `pregunta` al modelo MODELO_LLM (temperatura 0) y devuelve el texto de la respuesta, limpio."""
    return _llamar(pregunta).message.content.strip()


def medir_respuesta(pregunta: str) -> dict:
    """Como preguntar_al_modelo, pero devuelve {"texto", "tokens", "segundos", "tokens_por_segundo"}."""
    r = _llamar(pregunta)
    tokens = r.eval_count or 0
    segundos = (r.eval_duration or 0) / NS_POR_SEGUNDO
    return {
        "texto": r.message.content.strip(),
        "tokens": tokens,
        "segundos": segundos,
        "tokens_por_segundo": tokens / segundos if segundos > 0 else 0.0,
    }


if __name__ == "__main__":
    print("Modelo en uso:", MODELO_LLM)
    print(preguntar_al_modelo("Saluda en una frase corta."))
    print(medir_respuesta("Nombra tres tipos de café en una sola línea."))
