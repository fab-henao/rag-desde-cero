"""Ejercicio 4.4 · Tu RAG completo, de punta a punta.

Solución de referencia.
"""
from comun import buscar, cargar_documentos, indexar, responder, trocear_documentos

COLECCION = "n4_ejercicio"
UMBRAL = 0.40
NO_LO_ENCUENTRO = "No lo encuentro en los documentos."


def indexar_corpus() -> int:
    trozos = trocear_documentos(cargar_documentos(), tamano=600, solapamiento=100)
    return indexar(trozos, coleccion=COLECCION, recrear=True)


def fuentes_unicas(trozos: list[dict]) -> list[str]:
    fuentes: list[str] = []
    for t in trozos:
        if t["fuente"] not in fuentes:
            fuentes.append(t["fuente"])
    return fuentes


def rag_completo(pregunta: str, k: int = 4) -> dict:
    trozos = buscar(pregunta, k=k, coleccion=COLECCION)
    if not trozos or trozos[0]["score"] < UMBRAL:
        return {"respuesta": NO_LO_ENCUENTRO, "fuentes": [], "trozos": trozos}
    respuesta = responder(pregunta, trozos, temperatura=0.1)
    return {"respuesta": respuesta, "fuentes": fuentes_unicas(trozos), "trozos": trozos}


if __name__ == "__main__":
    print("Indexando...", indexar_corpus(), "trozos")
    for p in ["¿Cuánto cuesta el Café Aurora?", "¿Cuál es la capital de Francia?"]:
        print(p, "->", rag_completo(p)["respuesta"])
