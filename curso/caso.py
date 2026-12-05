"""Casos prácticos: el alumno escribe su respuesta y se evalúa con una rúbrica.

Dos modos:
  - IA local como evaluadora (LLM-as-judge): el modelo puntúa cada criterio y comenta.
  - Autoevaluación: ves la solución de referencia y te puntúas con honestidad.
"""
import difflib
import json
import re
from pathlib import Path

from comun.config import MODELO_LLM
from comun.llm import cliente_ollama
from ollama import ResponseError

PROMPT_EVALUADOR = """Eres un profesor exigente pero justo que corrige un caso práctico de un curso de RAG,
embeddings y bases de datos vectoriales. Evalúa SOLO lo que la persona escribió.

=== ENUNCIADO DEL CASO ===
{caso}

=== RÚBRICA ===
{rubrica}

=== SOLUCIÓN DE REFERENCIA (solo para ti, no la reveles textualmente) ===
{referencia}

=== RESPUESTA DEL ALUMNO ===
{respuesta}

CÓMO PUNTUAR CADA CRITERIO:
1. Busca en la referencia los elementos concretos que ese criterio exige (datos del caso, razonamientos, cifras).
2. Busca en la respuesta del alumno la frase que mejor demuestre esos elementos y cópiala LITERALMENTE en "evidencia".
3. Puntaje máximo solo si la respuesta cubre todos los elementos con datos concretos del caso.
   Afirmaciones genéricas o vagas ("está bien", "usaría cualquiera", "no veo problemas") valen 0.
   Si no hay ninguna frase que lo demuestre, "evidencia" queda vacía y el puntaje es 0.

Devuelve SOLO un JSON con esta forma exacta:
{{"criterios": [{{"criterio": "<nombre exacto del criterio>", "evidencia": "<frase copiada tal cual de la respuesta del alumno, o vacío>", "puntaje": <entero entre 0 y el máximo>, "comentario": "<1-2 frases concretas: qué cubrió y qué faltó>"}}],
  "fortalezas": "<1-2 frases>", "a_mejorar": "<1-2 frases con una acción concreta>"}}"""


def _palabras(texto: str) -> list[str]:
    return re.findall(r"\w+", texto.lower())


def _evidencia_valida(evidencia: str, respuesta: str) -> bool:
    """La evidencia debe existir de verdad en la respuesta (evita que el modelo invente o puntúe en el aire).

    Se compara palabra a palabra, ignorando comillas, negritas y otros símbolos que el modelo
    suele cambiar al copiar: al menos el 70 % de la frase citada debe aparecer seguida en la respuesta.
    """
    e, r = _palabras(evidencia), _palabras(respuesta)
    if len(e) < 4:
        return False
    m = difflib.SequenceMatcher(None, e, r, autojunk=False).find_longest_match(0, len(e), 0, len(r))
    return m.size >= 0.7 * len(e)


def _a_entero(valor) -> int:
    """Acepta 3, 3.0, "3", "3/4" o "3 puntos"."""
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(valor))
    return round(float(m.group().replace(",", "."))) if m else 0


def _emparejar_criterio(nombre: str, criterios: list[str]) -> str | None:
    """Busca el criterio de la rúbrica más parecido al nombre que devolvió el modelo."""
    if nombre in criterios:
        return nombre
    parecidos = difflib.get_close_matches(nombre.lower(), [c.lower() for c in criterios], n=1, cutoff=0.6)
    return next((c for c in criterios if c.lower() == parecidos[0]), None) if parecidos else None


def ruta_respuesta(nivel: dict) -> Path:
    return nivel["_dir"] / "respuestas" / "caso.md"


def crear_plantilla(nivel: dict) -> Path:
    ruta = ruta_respuesta(nivel)
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        caso = nivel["caso"]
        lineas = [f"# Mi respuesta · Caso práctico del nivel {nivel['nivel']}", ""]
        lineas += ["<!-- Escribe debajo de cada encabezado. Puedes pegar código, resultados y capturas en texto. -->", ""]
        for entregable in caso.get("entregables", ["Respuesta"]):
            lineas += [f"## {entregable}", "", ""]
        ruta.write_text("\n".join(lineas), encoding="utf-8")
    return ruta


def respuesta_vacia(texto: str) -> bool:
    contenido = [l for l in texto.splitlines() if l.strip() and not l.startswith("#") and not l.startswith("<!--")]
    return len(" ".join(contenido)) < 40


def evaluar_con_ia(nivel: dict) -> dict:
    caso = nivel["caso"]
    enunciado = (nivel["_dir"] / caso["archivo"]).read_text(encoding="utf-8")
    referencia_ruta = nivel["_dir"] / caso.get("referencia", "")
    referencia = referencia_ruta.read_text(encoding="utf-8") if referencia_ruta.is_file() else "(no disponible)"
    respuesta = ruta_respuesta(nivel).read_text(encoding="utf-8")
    rubrica = "\n".join(f"- {c['criterio']} (máximo {c['max']}): {c['descripcion']}" for c in caso["rubrica"])
    prompt = PROMPT_EVALUADOR.format(caso=enunciado, rubrica=rubrica, referencia=referencia, respuesta=respuesta)
    # num_ctx amplio: enunciado + rúbrica + referencia + respuesta superan los 4.096 tokens por defecto
    datos: dict = {}
    # Un modelo pequeño a veces entra en bucle y repite tokens: reintentamos con algo de variación.
    for intento, temperatura in enumerate((0.0, 0.3, 0.6)):
        try:
            r = cliente_ollama.chat(
                model=MODELO_LLM,
                messages=[{"role": "user", "content": prompt}],
                format="json",
                options={"temperature": temperatura, "num_ctx": 16384, "num_predict": 2000,
                         "repeat_penalty": 1.15, "seed": 7 + intento},
            )
            datos = json.loads(r.message.content)
            if isinstance(datos, dict) and datos.get("criterios"):
                break
        except (ResponseError, json.JSONDecodeError):
            continue
    maximos = {c["criterio"]: c["max"] for c in caso["rubrica"]}
    nombres = list(maximos)
    puntajes = {}
    for posicion, item in enumerate(datos.get("criterios", []) if isinstance(datos, dict) else []):
        nombre = _emparejar_criterio(str(item.get("criterio", "")), nombres)
        if nombre is None and posicion < len(nombres) and nombres[posicion] not in puntajes:
            nombre = nombres[posicion]  # el modelo cambió el nombre: usamos el orden de la rúbrica
        if nombre and nombre not in puntajes:
            puntaje = max(0, min(_a_entero(item.get("puntaje", 0)), maximos[nombre]))
            comentario = item.get("comentario", "")
            if puntaje and not _evidencia_valida(str(item.get("evidencia", "")), respuesta):
                puntaje = 0
                comentario = "Sin una frase concreta de tu respuesta que lo demuestre. " + comentario
            puntajes[nombre] = {"puntaje": puntaje, "comentario": comentario}
    for nombre in maximos:
        puntajes.setdefault(nombre, {"puntaje": 0, "comentario": "El evaluador no lo puntuó."})
    return {
        "criterios": puntajes,
        "fortalezas": datos.get("fortalezas", ""),
        "a_mejorar": datos.get("a_mejorar", ""),
        "puntaje": sum(p["puntaje"] for p in puntajes.values()),
        "max": sum(maximos.values()),
    }
