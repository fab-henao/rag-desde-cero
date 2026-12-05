"""Ejercicio 4.3 · Construir el prompt de un RAG (contexto numerado + citas).

Solución de referencia.
"""
import re

SEPARADOR = "›"

SISTEMA = """Eres el asistente interno de Nébula Café.
Responde SOLO con la información del CONTEXTO que te entregan.
Si la respuesta no está en el contexto, responde exactamente: "No lo encuentro en los documentos."
Cita las fuentes con su número entre corchetes, por ejemplo [1] o [2][3].
Responde en español, en pocas frases."""


def formatear_contexto(trozos: list[dict]) -> str:
    if not trozos:
        return "(sin resultados)"
    bloques = []
    for i, t in enumerate(trozos, start=1):
        origen = t["fuente"]
        if t.get("seccion"):
            origen = f"{origen} {SEPARADOR} {t['seccion']}"
        bloques.append(f"[{i}] (fuente: {origen})\n{t['texto']}")
    return "\n\n".join(bloques)


def construir_mensajes(pregunta: str, trozos: list[dict], sistema: str = SISTEMA) -> list[dict]:
    return [
        {"role": "system", "content": sistema},
        {"role": "user", "content": f"CONTEXTO:\n{formatear_contexto(trozos)}\n\nPREGUNTA: {pregunta}"},
    ]


def extraer_citas(respuesta: str) -> list[int]:
    numeros = set()
    for grupo in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", respuesta):
        numeros.update(int(n) for n in grupo.split(","))
    return sorted(numeros)


if __name__ == "__main__":
    trozos = [
        {"fuente": "menu.md", "seccion": "Bebidas de autor", "texto": "- **Café Aurora**: ... Precio: $3.900."},
        {"fuente": "nota.txt", "texto": "Texto sin sección."},
    ]
    print(formatear_contexto(trozos))
    print(extraer_citas("Cuesta $3.900 [1]."))
