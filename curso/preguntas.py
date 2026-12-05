"""Mostrar y corregir preguntas de los distintos tipos.

Tipos soportados (campo "tipo" en preguntas.json):
  opcion_multiple     opciones: [..], correcta: índice
  verdadero_falso     correcta: true/false
  multiple_respuesta  opciones: [..], correctas: [índices]
  numerica            respuesta: número, tolerancia: número (opcional, 0.01 por defecto)
  ordenar             elementos: [..] en el ORDEN CORRECTO (se muestran mezclados)
  completar           respuestas_aceptadas: ["..."] (sin importar mayúsculas ni tildes)
"""
import random
import re
import unicodedata

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.syntax import Syntax

console = Console()
LETRAS = "abcdefgh"


def _normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFD", str(texto).strip().lower())
    return " ".join("".join(c for c in texto if unicodedata.category(c) != "Mn").split())


def _pedir(mensaje: str, validar) -> object:
    while True:
        try:
            valor = validar(Prompt.ask(mensaje).strip())
            if valor is not None:
                return valor
        except (ValueError, IndexError):
            pass
        console.print("[yellow]Respuesta no válida, inténtalo de nuevo.[/]")


def interpretar_numero(texto: str) -> list[float]:
    """Lecturas posibles de un número escrito por una persona.

    "32.768" puede ser 32768 (punto de miles) o 32.768 (punto decimal); "0,87" es 0.87;
    "1.024.000" es 1024000. Devuelve todas las lecturas razonables y se acepta si alguna acierta.
    """
    t = texto.strip().replace(" ", "").replace("_", "")
    if not t:
        raise ValueError
    lecturas = set()
    if "," in t and "." in t:  # el último separador es el decimal
        decimal = "," if t.rfind(",") > t.rfind(".") else "."
        miles = "." if decimal == "," else ","
        lecturas.add(float(t.replace(miles, "").replace(decimal, ".")))
    else:
        sep = "," if "," in t else "." if "." in t else None
        if sep is None:
            lecturas.add(float(t))
        else:
            if t.count(sep) == 1:
                lecturas.add(float(t.replace(sep, ".")))
            if re.fullmatch(rf"-?\d{{1,3}}(\{sep}\d{{3}})+", t):
                lecturas.add(float(t.replace(sep, "")))
    if not lecturas:
        raise ValueError
    return sorted(lecturas)


def _letras_a_indices(texto: str, n: int) -> list[int]:
    partes = [p for p in texto.replace(" ", ",").lower().split(",") if p]
    indices = [LETRAS.index(p) for p in partes]
    if not indices or any(i >= n for i in indices):
        raise ValueError
    return sorted(set(indices))


def hacer_pregunta(q: dict, numero: int, total: int, mostrar_feedback: bool = True) -> bool:
    """Muestra la pregunta, lee la respuesta y devuelve True si es correcta."""
    titulo = f"Pregunta {numero}/{total} · {q.get('tema', '')} · {'★' * q.get('dificultad', 1)}"
    console.print(Panel(Markdown(q["pregunta"]), title=titulo, title_align="left", border_style="cyan"))
    if q.get("codigo"):
        console.print(Syntax(q["codigo"], "python", theme="monokai", line_numbers=False))

    tipo = q["tipo"]
    texto_correcto = ""

    if tipo == "opcion_multiple":
        orden = list(range(len(q["opciones"])))
        random.shuffle(orden)
        for letra, i in zip(LETRAS, orden):
            console.print(f"  [bold]{letra})[/] {q['opciones'][i]}")
        elegido = _pedir("Tu respuesta (letra)", lambda t: orden[LETRAS.index(t.lower())] if len(t) == 1 else None)
        correcto = elegido == q["correcta"]
        texto_correcto = q["opciones"][q["correcta"]]

    elif tipo == "verdadero_falso":
        valor = _pedir("¿Verdadero o falso? (v/f)", lambda t: {"v": True, "f": False}.get(t.lower()[:1]))
        correcto = valor == q["correcta"]
        texto_correcto = "Verdadero" if q["correcta"] else "Falso"

    elif tipo == "multiple_respuesta":
        orden = list(range(len(q["opciones"])))
        random.shuffle(orden)
        for letra, i in zip(LETRAS, orden):
            console.print(f"  [bold]{letra})[/] {q['opciones'][i]}")
        console.print("  [dim](puede haber varias correctas; escribe las letras separadas por coma, ej: a,c)[/]")
        elegidas = _pedir("Tus respuestas", lambda t: sorted(orden[i] for i in _letras_a_indices(t, len(orden))))
        correcto = elegidas == sorted(q["correctas"])
        texto_correcto = " · ".join(q["opciones"][i] for i in sorted(q["correctas"]))

    elif tipo == "numerica":
        candidatos = _pedir("Tu respuesta (número)", interpretar_numero)
        correcto = any(abs(v - float(q["respuesta"])) <= float(q.get("tolerancia", 0.01)) for v in candidatos)
        texto_correcto = str(q["respuesta"])

    elif tipo == "ordenar":
        elementos = q["elementos"]
        mezcla = list(range(len(elementos)))
        while len(elementos) > 1 and mezcla == sorted(mezcla):
            random.shuffle(mezcla)
        for n, i in enumerate(mezcla, start=1):
            console.print(f"  [bold]{n}.[/] {elementos[i]}")

        def _orden(t: str):
            nums = [int(x) for x in t.replace(" ", ",").split(",") if x]
            if sorted(nums) != list(range(1, len(elementos) + 1)):
                raise ValueError
            return [mezcla[x - 1] for x in nums]

        respuesta = _pedir("Escribe los números en el orden correcto (ej: 3,1,2,4)", _orden)
        correcto = respuesta == list(range(len(elementos)))
        texto_correcto = " → ".join(elementos)

    elif tipo == "completar":
        texto = _pedir("Tu respuesta", lambda t: t or None)
        correcto = _normalizar(texto) in {_normalizar(r) for r in q["respuestas_aceptadas"]}
        texto_correcto = q["respuestas_aceptadas"][0]

    else:
        raise ValueError(f"Tipo de pregunta desconocido: {tipo}")

    if mostrar_feedback:
        if correcto:
            console.print("[bold green]✔ ¡Correcto![/]")
        else:
            console.print(f"[bold red]✘ Incorrecto.[/] Respuesta correcta: [bold]{texto_correcto}[/]")
        if q.get("explicacion"):
            console.print(Panel(Markdown(q["explicacion"]), title="Por qué", border_style="dim"))
        console.print()
    return correcto


def respuesta_correcta_texto(q: dict) -> str:
    t = q["tipo"]
    if t == "opcion_multiple":
        return q["opciones"][q["correcta"]]
    if t == "verdadero_falso":
        return "Verdadero" if q["correcta"] else "Falso"
    if t == "multiple_respuesta":
        return " · ".join(q["opciones"][i] for i in sorted(q["correctas"]))
    if t == "numerica":
        return str(q["respuesta"])
    if t == "ordenar":
        return " → ".join(q["elementos"])
    if t == "completar":
        return q["respuestas_aceptadas"][0]
    return "?"


def elegir_estratificado(pool: list[dict], n: int) -> list[dict]:
    """Elige n preguntas repartidas entre temas (para que el examen cubra todo el nivel)."""
    por_tema: dict[str, list[dict]] = {}
    for q in pool:
        por_tema.setdefault(q.get("tema", "general"), []).append(q)
    for lista in por_tema.values():
        random.shuffle(lista)
    elegidas: list[dict] = []
    while len(elegidas) < min(n, len(pool)):
        for lista in por_tema.values():
            if lista and len(elegidas) < n:
                elegidas.append(lista.pop())
    random.shuffle(elegidas)
    return elegidas
